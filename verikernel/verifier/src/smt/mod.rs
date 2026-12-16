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

mod obligations;
mod shared_init;

use crate::ptx::{VarKind, VarTable, VarUniformity};
use obligations::{emit_array_read_axioms, emit_obligation_assertions, needs_qf_nia};
use shared_init::{all_writers_local_cta, discharge_shared_read_init_exact_lia};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};
use verikernel_core::fast_prove::{fast_is_proved, fast_prune_shared_writers};
use verikernel_core::ir::{
    ArithObligation, CmpOp, LinearCmp, LinearExpr, LinearTerm, SwizzleKind, VarScope,
};
use verikernel_core::linear::VarIntervalBound;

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
pub(crate) enum SmtResult {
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
pub(crate) struct ObligationContext<'a> {
    pub(crate) var_table: &'a VarTable,
    pub(crate) region_limits: &'a BTreeMap<u32, u32>,
    pub(crate) mode: SolverMode,
    pub(crate) timeout_ms: u64,
}

/// Precomputed cloned-variable closures shared across an incremental batch so `_t2`, `_c2`, and
/// `_g2` declarations and axioms are emitted once in the preamble rather than per `(push 1)`.
pub(super) struct ClonedVarSets {
    pub(super) t2: BTreeSet<u32>,
    pub(super) c2: Option<BTreeSet<u32>>,
    pub(super) g2: Option<BTreeSet<u32>>,
}

impl ClonedVarSets {
    fn new(vars: &VarTable, include_c2: bool, include_g2: bool) -> Self {
        let t2 = vars.clone_closure(var_seed_at_or_above(vars, VarUniformity::Thread, false));
        let c2 = include_c2
            .then(|| vars.clone_closure(var_seed_at_or_above(vars, VarUniformity::Cta, false)));
        let g2 = include_g2
            .then(|| vars.clone_closure(var_seed_at_or_above(vars, VarUniformity::Rank, false)));
        Self { t2, c2, g2 }
    }
}

/// Runs `f` across `solvers`, executing `Z3` and `CVC5` concurrently in `Dual` mode while
/// preserving deterministic slice order in the returned vector.
fn run_solvers_parallel<T: Send>(
    solvers: &[&'static str],
    f: impl Fn(&'static str) -> Result<T, String> + Sync,
) -> Vec<(&'static str, Result<T, String>)> {
    if solvers.len() <= 1 {
        return solvers.iter().map(|&s| (s, f(s))).collect();
    }
    let f_ref = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = solvers
            .iter()
            .map(|&s| (s, scope.spawn(move || f_ref(s))))
            .collect();
        handles
            .into_iter()
            .map(|(s, h)| {
                let res = h
                    .join()
                    .unwrap_or_else(|_| Err(format!("solver thread `{s}` panicked")));
                (s, res)
            })
            .collect()
    })
}

fn collect_unconditional_var_bounds(vars: &VarTable) -> Vec<VarIntervalBound> {
    let mut out = Vec::new();
    for v in vars.all() {
        if let (Some(lo), Some(hi)) = (v.min_val, v.max_val) {
            out.push(VarIntervalBound {
                var_id: v.id,
                scope: v.scope(),
                lo,
                hi,
            });
        }
    }
    out
}

/// Discharges a batch of certified `ArithObligation`s using the zero-TCB verified pre-discharger
/// followed by deduplicated, preamble-hoisted incremental `(push 1)/(pop 1)` dual-SMT sessions,
/// with a mandatory preamble satisfiability check preceding every `Proved` verdict.
pub(crate) fn discharge_obligations(
    obligations: &[ArithObligation],
    ctx: &ObligationContext<'_>,
) -> Vec<SmtResult> {
    if obligations.is_empty() {
        return Vec::new();
    }

    let var_bounds = collect_unconditional_var_bounds(ctx.var_table);
    let region_limits_vec: Vec<(u32, u32)> =
        ctx.region_limits.iter().map(|(&k, &v)| (k, v)).collect();

    let mut fast_proved_indices = Vec::new();
    let mut pruned_owned: Vec<Option<ArithObligation>> =
        (0..obligations.len()).map(|_| None).collect();
    let mut lia_indices = Vec::new();
    let mut nia_indices = Vec::new();
    let mut exact_lia_indices = Vec::new();

    for (idx, ob) in obligations.iter().enumerate() {
        if fast_is_proved(ob, &var_bounds, &region_limits_vec) {
            fast_proved_indices.push(idx);
            continue;
        }
        if let ArithObligation::SharedReadInitialized {
            site_id,
            region_id,
            byte_offset,
            width_bytes,
            swizzle,
            swizzle_row,
            addr_lanes,
            guards,
            writers,
        } = ob
            && !writers.is_empty()
        {
            let kept = fast_prune_shared_writers(
                byte_offset,
                *width_bytes,
                *swizzle,
                writers,
                &var_bounds,
            );
            if kept.len() < writers.len() {
                pruned_owned[idx] = Some(ArithObligation::SharedReadInitialized {
                    site_id: *site_id,
                    region_id: *region_id,
                    byte_offset: byte_offset.duplicate(),
                    width_bytes: *width_bytes,
                    swizzle: *swizzle,
                    swizzle_row: swizzle_row.as_ref().map(LinearExpr::duplicate),
                    addr_lanes: *addr_lanes,
                    guards: guards.iter().map(LinearCmp::duplicate).collect(),
                    writers: kept,
                });
            }
        }
        let eff_ob = pruned_owned[idx].as_ref().unwrap_or(ob);
        if let ArithObligation::SharedReadInitialized { writers, .. } = eff_ob
            && !writers.is_empty()
            && !all_writers_local_cta(writers)
        {
            exact_lia_indices.push(idx);
        } else if needs_qf_nia(eff_ob, ctx.var_table) {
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

    let mut qflia_preamble_status: Option<Result<(), String>> = None;
    if !lia_indices.is_empty() {
        let lia_obs: Vec<&ArithObligation> = lia_indices
            .iter()
            .map(|&i| pruned_owned[i].as_ref().unwrap_or(&obligations[i]))
            .collect();
        match discharge_batch_incremental(&lia_obs, ctx, "QF_LIA") {
            Ok(lia_res) => {
                qflia_preamble_status = Some(Ok(()));
                for (pos, r) in lia_indices.into_iter().zip(lia_res) {
                    let eff_ob = pruned_owned[pos].as_ref().unwrap_or(&obligations[pos]);
                    // Confirm any non-Proved QF fast-path SharedReadInitialized (with writers) using
                    // exact quantified Presburger LIA to eliminate same-thread witness false
                    // positives cleanly.
                    if matches!(eff_ob, ArithObligation::SharedReadInitialized { writers, .. } if !writers.is_empty())
                        && !matches!(r, SmtResult::Proved)
                    {
                        exact_lia_indices.push(pos);
                    } else {
                        results[pos] = r;
                    }
                }
            }
            Err(reason) => {
                qflia_preamble_status = Some(Err(reason.clone()));
                for pos in lia_indices {
                    results[pos] = SmtResult::Unknown {
                        reason: reason.clone(),
                    };
                }
            }
        }
    }

    if !nia_indices.is_empty() {
        let nia_obs: Vec<&ArithObligation> = nia_indices
            .iter()
            .map(|&i| pruned_owned[i].as_ref().unwrap_or(&obligations[i]))
            .collect();
        match discharge_batch_incremental(&nia_obs, ctx, "QF_NIA") {
            Ok(nia_res) => {
                for (pos, r) in nia_indices.into_iter().zip(nia_res) {
                    results[pos] = r;
                }
            }
            Err(reason) => {
                for pos in nia_indices {
                    results[pos] = SmtResult::Unknown {
                        reason: reason.clone(),
                    };
                }
            }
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
                let eff_ob = pruned_owned[pos].as_ref().unwrap_or(&obligations[pos]);
                results[pos] = discharge_shared_read_init_exact_lia(eff_ob, &lia_preamble, ctx);
            }
        }
    }

    if !fast_proved_indices.is_empty() {
        let preamble_status = match qflia_preamble_status {
            Some(status) => status,
            None => {
                let qflia_preamble = emit_var_preamble(ctx.var_table, "QF_LIA", false);
                check_preamble_satisfiable(&qflia_preamble, ctx.mode, ctx.timeout_ms)
            }
        };
        match preamble_status {
            Ok(()) => {
                for pos in fast_proved_indices {
                    results[pos] = SmtResult::Proved;
                }
            }
            Err(reason) => {
                for pos in fast_proved_indices {
                    results[pos] = SmtResult::Unknown {
                        reason: reason.clone(),
                    };
                }
            }
        }
    }

    results
}

/// Runs a standalone quantifier-free SMT-LIB2 check (single `(check-sat)`) across ALL configured
/// solvers without short-circuiting, returning `Disagreement` if Z3 and CVC5 conflict.
pub(crate) fn check_raw_smt2(
    script_without_model: &str,
    mode: SolverMode,
    timeout_ms: u64,
) -> SmtResult {
    let solvers = active_solvers(mode);
    let outcomes = run_solvers_parallel(solvers, |solver| {
        run_solver_statuses(solver, script_without_model, false, timeout_ms, 1)
            .map(|mut v| v.remove(0))
    });
    combine_single_outcomes(&outcomes, BTreeMap::new)
}

/// Runs a standalone SMT-LIB2 check that includes a preamble vacuity check (`(check-sat)` before
/// `(push 1)`) and fetches a counterexample witness on `sat`.
pub(crate) fn check_checked_smt2_with_witness(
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
    let per_solver = run_solvers_parallel(solvers, |solver| {
        run_solver_statuses(solver, &script, true, timeout_ms, 2)
    });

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
    let per_solver = run_solvers_parallel(active_solvers(mode), |solver| {
        run_solver_statuses(solver, &script, false, timeout_ms, 1)
    });
    for (solver, res) in per_solver {
        match res {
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

fn discharge_batch_incremental(
    obs: &[&ArithObligation],
    ctx: &ObligationContext<'_>,
    logic: &str,
) -> Result<Vec<SmtResult>, String> {
    let include_t2_arr = obs.iter().any(|ob| {
        matches!(
            ob,
            ArithObligation::SharedAccessDisjoint {
                is_cluster: false,
                ..
            }
        )
    });
    let include_c2 = obs.iter().any(|ob| {
        matches!(
            ob,
            ArithObligation::SharedAccessDisjoint {
                is_cluster: true,
                ..
            }
        )
    });
    let include_g2 = obs
        .iter()
        .any(|ob| matches!(ob, ArithObligation::GlobalAccessDisjoint { .. }));
    let clones = ClonedVarSets::new(ctx.var_table, include_c2, include_g2);

    // Canonical deduplication: identical assertion bodies execute once per incremental batch.
    let mut dedup_slot: BTreeMap<(bool, String), usize> = BTreeMap::new();
    let mut unique_queries: Vec<(bool, String, usize, Vec<usize>)> = Vec::new();
    for (i, ob) in obs.iter().enumerate() {
        let mut body = String::new();
        emit_obligation_assertions(&mut body, ob, ctx, &clones);
        let skip_qf_model = matches!(
            ob,
            ArithObligation::SharedReadInitialized { writers, .. } if !writers.is_empty()
        );
        let key = (skip_qf_model, body);
        if let Some(&slot) = dedup_slot.get(&key) {
            unique_queries[slot].3.push(i);
        } else {
            let slot = unique_queries.len();
            let (skip_flag, body_str) = key;
            dedup_slot.insert((skip_flag, body_str.clone()), slot);
            unique_queries.push((skip_flag, body_str, i, vec![i]));
        }
    }

    let active_vars = collect_active_vars_for_batch(ctx.var_table, &unique_queries);
    let cloned_cone_t2 = collect_cloned_cone_vars(ctx.var_table, &unique_queries, include_t2_arr);
    let cloned_cone_cg = if include_c2 || include_g2 {
        Some(collect_cloned_cone_vars(
            ctx.var_table,
            &unique_queries,
            true,
        ))
    } else {
        None
    };
    let pruned_clones = ClonedVarSets {
        t2: clones
            .t2
            .iter()
            .copied()
            .filter(|id| active_vars.contains(id) && cloned_cone_t2.contains(id))
            .collect(),
        c2: clones.c2.as_ref().map(|s| {
            let cone = cloned_cone_cg.as_ref().unwrap_or(&cloned_cone_t2);
            s.iter()
                .copied()
                .filter(|id| active_vars.contains(id) && cone.contains(id))
                .collect()
        }),
        g2: clones.g2.as_ref().map(|s| {
            let cone = cloned_cone_cg.as_ref().unwrap_or(&cloned_cone_t2);
            s.iter()
                .copied()
                .filter(|id| active_vars.contains(id) && cone.contains(id))
                .collect()
        }),
    };

    let mut batch_script = emit_var_preamble_with_clones(
        ctx.var_table,
        logic,
        false,
        include_t2_arr,
        &pruned_clones,
        Some(&active_vars),
    );
    // Mandatory preamble vacuity check (`lines[0]` MUST be `sat`).
    batch_script.push_str("(check-sat)\n");
    for (_, body, _, _) in &unique_queries {
        batch_script.push_str("(push 1)\n");
        batch_script.push_str(body);
        batch_script.push_str("(check-sat)\n(pop 1)\n");
    }

    let expected_lines = 1 + unique_queries.len();
    let solvers = active_solvers(ctx.mode);
    let per_solver = run_solvers_parallel(solvers, |solver| {
        run_solver_statuses(solver, &batch_script, true, ctx.timeout_ms, expected_lines)
    });

    // Fail closed across the entire batch if the preamble is unsatisfiable or unknown on any solver.
    for (solver, res) in &per_solver {
        if let Ok(lines) = res
            && lines.first().map(String::as_str) != Some("sat")
        {
            return Err(format!(
                "{solver} preamble vacuity check returned {:?} (unsatisfiable bounds/axioms cannot prove obligations)",
                lines.first()
            ));
        }
    }

    let mut out = vec![
        SmtResult::Unknown {
            reason: "uninitialized".to_string()
        };
        obs.len()
    ];
    for (ui, (skip_qf_model, _, rep_idx, members)) in unique_queries.iter().enumerate() {
        let query_outcomes: Vec<(&'static str, Result<String, String>)> = per_solver
            .iter()
            .map(|(s, r)| {
                let st = match r {
                    Ok(lines) => Ok(lines[ui + 1].clone()),
                    Err(e) => Err(e.clone()),
                };
                (*s, st)
            })
            .collect();

        // Skip model fetching on QF fast-path SharedReadInitialized with writers: non-Proved results
        // are immediately promoted to exact quantified LIA, which fetches the true witness.
        let res = combine_single_outcomes(&query_outcomes, || {
            if *skip_qf_model {
                return BTreeMap::new();
            }
            let solver = first_sat_solver(&query_outcomes);
            fetch_counterexample_model(solver, obs[*rep_idx], ctx, logic)
        });
        for &m in members {
            out[m] = res.clone();
        }
    }
    Ok(out)
}

fn fetch_counterexample_model(
    solver: &'static str,
    ob: &ArithObligation,
    ctx: &ObligationContext<'_>,
    logic: &str,
) -> BTreeMap<String, i64> {
    let include_t2_arr = matches!(
        ob,
        ArithObligation::SharedAccessDisjoint {
            is_cluster: false,
            ..
        }
    );
    let include_c2 = matches!(
        ob,
        ArithObligation::SharedAccessDisjoint {
            is_cluster: true,
            ..
        }
    );
    let include_g2 = matches!(ob, ArithObligation::GlobalAccessDisjoint { .. });
    let clones = ClonedVarSets::new(ctx.var_table, include_c2, include_g2);
    let mut script =
        emit_var_preamble_with_clones(ctx.var_table, logic, true, include_t2_arr, &clones, None);
    emit_obligation_assertions(&mut script, ob, ctx, &clones);
    script.push_str("(check-sat)\n(get-model)\n");

    let Ok(stdout) = run_solver_raw(solver, &script, false, ctx.timeout_ms) else {
        return BTreeMap::new();
    };
    parse_smt_model(&stdout, ctx.var_table)
}

pub(super) fn var_seed_at_or_above(
    vars: &VarTable,
    min_uniformity: VarUniformity,
    coords_only: bool,
) -> BTreeSet<u32> {
    vars.all()
        .iter()
        .filter(|v| v.uniformity >= min_uniformity && (!coords_only || v.is_coord()))
        .map(|v| v.id)
        .collect()
}

/// Collects declarations (`(sym Int)` binders) and domain/equality/extra-cmp assertions for a
/// cloned variable subset `cloned` under `suffix`. Shared across top-level preambles (`_t2`),
/// cluster/grid disjointness push scopes (`_c2`/`_g2`), and quantified `LIA` writers (`_w{i}`).
pub(super) fn collect_cloned_var_axioms(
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

pub(super) fn emit_cloned_decls_and_axioms(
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

fn collect_expr_var_ids(e: &LinearExpr, out: &mut BTreeSet<u32>) {
    for t in &e.terms {
        out.insert(t.var_id);
    }
}

fn collect_cmp_var_ids(c: &LinearCmp, out: &mut BTreeSet<u32>) {
    collect_expr_var_ids(&c.lhs, out);
    collect_expr_var_ids(&c.rhs, out);
}

fn scan_smt_body_var_ids(body: &str, out: &mut BTreeSet<u32>) {
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        if bytes[i] == b'v'
            && bytes[i + 1] == b'_'
            && bytes[i + 2].is_ascii_digit()
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
        {
            let mut j = i + 2;
            let mut id: u32 = 0;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                id = id
                    .saturating_mul(10)
                    .saturating_add(u32::from(bytes[j] - b'0'));
                j += 1;
            }
            out.insert(id);
            i = j;
        } else {
            i += 1;
        }
    }
}

/// Returns the set of `VarTable` IDs that are either referenced by the batch's SMT queries,
/// referenced by any `VarTable` axiom/definition/coordinate, or have an empty/divisibility domain.
/// Any variable omitted from this set is a disconnected, guaranteed-satisfiable free leaf whose
/// omission preserves exact logical equivalence while eliminating dead solver state.
fn collect_active_vars_for_batch(
    vars: &VarTable,
    unique_queries: &[(bool, String, usize, Vec<usize>)],
) -> BTreeSet<u32> {
    let mut active = BTreeSet::new();
    for (_, body, _, _) in unique_queries {
        scan_smt_body_var_ids(body, &mut active);
    }
    for (lhs, rhs) in vars.equalities() {
        collect_expr_var_ids(lhs, &mut active);
        collect_expr_var_ids(rhs, &mut active);
    }
    for cmp in vars.extra_cmps() {
        collect_cmp_var_ids(cmp, &mut active);
    }
    for v in vars.all() {
        let empty_domain = v.min_val.zip(v.max_val).is_some_and(|(lo, hi)| lo > hi);
        // `loop_stage_prev_*` is a total cyclic predecessor `ite(s == 0, N-1, s-1)` over
        // `[0, N-1]`: when unreferenced by any query/equality/extra_cmp, omitting it is a
        // sound definitional pruning that avoids exponential ITE splitting in CVC5/Z3.
        let is_dead_stage_prev = v.kind == VarKind::RingStagePrev && !active.contains(&v.id);
        if is_dead_stage_prev {
            continue;
        }
        if v.is_coord()
            || empty_domain
            || v.multiple_of.is_some()
            || v.linear_def.is_some()
            || v.ite_def.is_some()
            || v.array_read.is_some()
        {
            active.insert(v.id);
        }
        if let Some(def) = &v.linear_def {
            collect_expr_var_ids(def, &mut active);
        }
        if let Some((cmp, t_e, f_e)) = &v.ite_def {
            collect_cmp_var_ids(cmp, &mut active);
            collect_expr_var_ids(t_e, &mut active);
            collect_expr_var_ids(f_e, &mut active);
        }
        if let Some(ar) = &v.array_read {
            for c in &ar.coords {
                collect_expr_var_ids(c, &mut active);
            }
        }
    }
    active
}

/// Computes the transitive cone of influence for cloned thread/CTA/grid copies (`_t2`, `_c2`, `_g2`),
/// seeding from variables referenced by the batch queries, launch coordinates, and (when needed)
/// array reads, without duplicating unrelated loop/ring Diophantine variables into cloned scopes.
fn collect_cloned_cone_vars(
    vars: &VarTable,
    unique_queries: &[(bool, String, usize, Vec<usize>)],
    include_arr: bool,
) -> BTreeSet<u32> {
    let mut cone = BTreeSet::new();
    for (_, body, _, _) in unique_queries {
        scan_smt_body_var_ids(body, &mut cone);
    }
    for v in vars.all() {
        if v.is_coord() || (include_arr && v.array_read.is_some()) {
            cone.insert(v.id);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        let snapshot: Vec<u32> = cone.iter().copied().collect();
        for vid in snapshot {
            let Some(v) = vars.get(vid) else {
                continue;
            };
            let before = cone.len();
            if let Some(def) = &v.linear_def {
                collect_expr_var_ids(def, &mut cone);
            }
            if let Some((cmp, t_e, f_e)) = &v.ite_def {
                collect_cmp_var_ids(cmp, &mut cone);
                collect_expr_var_ids(t_e, &mut cone);
                collect_expr_var_ids(f_e, &mut cone);
            }
            if let Some(ar) = &v.array_read {
                for c in &ar.coords {
                    collect_expr_var_ids(c, &mut cone);
                }
            }
            if cone.len() > before {
                changed = true;
            }
        }
        for (lhs, rhs) in vars.equalities() {
            if expr_mentions_any(lhs, &cone) || expr_mentions_any(rhs, &cone) {
                let before = cone.len();
                collect_expr_var_ids(lhs, &mut cone);
                collect_expr_var_ids(rhs, &mut cone);
                if cone.len() > before {
                    changed = true;
                }
            }
        }
        for cmp in vars.extra_cmps() {
            if cmp_mentions_any(cmp, &cone) {
                let before = cone.len();
                collect_cmp_var_ids(cmp, &mut cone);
                if cone.len() > before {
                    changed = true;
                }
            }
        }
        for v in vars.all() {
            if cone.contains(&v.id) {
                continue;
            }
            let touches = v
                .linear_def
                .as_ref()
                .is_some_and(|e| expr_mentions_any(e, &cone))
                || v.ite_def.as_ref().is_some_and(|(cmp, t_e, f_e)| {
                    cmp_mentions_any(cmp, &cone)
                        || expr_mentions_any(t_e, &cone)
                        || expr_mentions_any(f_e, &cone)
                });
            if touches && v.kind != VarKind::RingStagePrev {
                cone.insert(v.id);
                changed = true;
            }
        }
    }
    cone
}

fn emit_var_preamble_with_clones(
    vars: &VarTable,
    logic: &str,
    produce_models: bool,
    include_t2_array_axioms: bool,
    clones: &ClonedVarSets,
    active_filter: Option<&BTreeSet<u32>>,
) -> String {
    let mut out = String::new();
    if produce_models {
        out.push_str("(set-option :produce-models true)\n");
    }
    let _ = writeln!(out, "(set-logic {logic})");

    let all_ids: BTreeSet<u32> = match active_filter {
        Some(f) => vars
            .all()
            .iter()
            .map(|v| v.id)
            .filter(|id| f.contains(id))
            .collect(),
        None => vars.all().iter().map(|v| v.id).collect(),
    };
    emit_cloned_decls_and_axioms(&mut out, vars, "", &all_ids);

    if !clones.t2.is_empty() {
        emit_cloned_decls_and_axioms(&mut out, vars, "_t2", &clones.t2);
    }
    if include_t2_array_axioms {
        emit_array_read_axioms(&mut out, vars, "_t2", &clones.t2);
    }
    if let Some(c2) = &clones.c2 {
        if !c2.is_empty() {
            emit_cloned_decls_and_axioms(&mut out, vars, "_c2", c2);
        }
        emit_array_read_axioms(&mut out, vars, "_c2", c2);
    }
    if let Some(g2) = &clones.g2 {
        if !g2.is_empty() {
            emit_cloned_decls_and_axioms(&mut out, vars, "_g2", g2);
        }
        emit_array_read_axioms(&mut out, vars, "_g2", g2);
    }
    out
}

/// Emits `(set-logic ...)`, variable declarations, domain bounds, divisibility, linear defs,
/// and extra equalities (such as 2D/3D `flat_tid == 32*warpid + laneid`) for both base and `_t2`.
pub(crate) fn emit_var_preamble(vars: &VarTable, logic: &str, produce_models: bool) -> String {
    let clones = ClonedVarSets::new(vars, false, false);
    emit_var_preamble_with_clones(vars, logic, produce_models, false, &clones, None)
}

fn cmp_mentions_coord(cmp: &LinearCmp, vars: &VarTable) -> bool {
    cmp.lhs
        .terms
        .iter()
        .chain(cmp.rhs.terms.iter())
        .any(|t| vars.get(t.var_id).is_some_and(|vi| vi.is_coord()))
}

/// Emits a `QF_LIA` preamble where dimension/scalar variables keep their domain bounds, `ite_def`,
/// and non-coord `extra_cmps`, while coordinate (`is_coord`) witness variables are declared free
/// (retaining only `linear_def` relations) so constructive coverage checks verify launch bounds
/// inside `(assert (not (and launch_bounds covered)))`.
pub(crate) fn emit_non_launch_preamble(vars: &VarTable) -> String {
    let mut out = String::new();
    // Ranges inferred from a legal thread are invalid assumptions for an
    // inverse witness. In particular, constraining tid / 8 to [0, 3] rules
    // out the very witness tid = 32 needed to detect a short launch. Keep
    // the Euclidean remainder range and the exact quotient equation.
    let quotients: BTreeSet<_> = vars.div_mod_entries().iter().map(|e| e.2).collect();
    out.push_str("(set-logic QF_LIA)\n");
    for v in vars.all() {
        let _ = writeln!(out, "(declare-const v_{} Int)", v.id);
    }
    for v in vars.all() {
        if v.is_coord() {
            if let Some(def) = &v.linear_def {
                let _ = writeln!(out, "(assert (= v_{} {}))", v.id, fmt_linear_expr(def, ""));
            }
            continue;
        }
        let derived = quotients.contains(&v.id) || v.linear_def.is_some() || v.ite_def.is_some();
        if !derived && let Some(mn) = v.min_val {
            let _ = writeln!(out, "(assert (>= v_{} {}))", v.id, fmt_int(mn));
        }
        if !derived && let Some(mx) = v.max_val {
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
pub(crate) fn emit_launch_bounds_conj(vars: &VarTable) -> String {
    let mut parts = Vec::new();
    for v in vars.all() {
        if !v.is_coord() {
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

pub(crate) fn fmt_int(v: i64) -> String {
    if v < 0 {
        format!("(- {})", v.unsigned_abs())
    } else {
        v.to_string()
    }
}

pub(crate) fn fmt_linear_expr(e: &LinearExpr, thread_suffix: &str) -> String {
    if e.terms.is_empty() {
        return fmt_int(e.constant);
    }
    let mut parts = Vec::with_capacity(e.terms.len() + 1);
    if e.constant != 0 {
        parts.push(fmt_int(e.constant));
    }
    for t in &e.terms {
        let sfx = if !matches!(t.scope, VarScope::WorldUniform | VarScope::CtaUniform) {
            thread_suffix
        } else {
            ""
        };
        push_scaled_var(&mut parts, t.coeff, format!("v_{}{sfx}", t.var_id));
    }
    join_sum(parts)
}

pub(super) fn fmt_linear_expr_by_set(
    e: &LinearExpr,
    suffix: &str,
    cloned: &BTreeSet<u32>,
) -> String {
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

pub(super) fn fmt_linear_expr_opt(
    e: &LinearExpr,
    suffix: &str,
    cloned: Option<&BTreeSet<u32>>,
) -> String {
    match cloned {
        Some(set) => fmt_linear_expr_by_set(e, suffix, set),
        None => fmt_linear_expr(e, suffix),
    }
}

pub(super) fn push_scaled_var(parts: &mut Vec<String>, coeff: i64, var_sym: String) {
    if coeff == 1 {
        parts.push(var_sym);
    } else if coeff == -1 {
        parts.push(format!("(- {var_sym})"));
    } else {
        parts.push(format!("(* {} {var_sym})", fmt_int(coeff)));
    }
}

pub(super) fn join_sum(mut parts: Vec<String>) -> String {
    if parts.is_empty() {
        "0".to_string()
    } else if parts.len() == 1 {
        parts.remove(0)
    } else {
        format!("(+ {})", parts.join(" "))
    }
}

pub(super) fn fmt_cmp_op(op: CmpOp, lhs: &str, rhs: &str) -> String {
    match op {
        CmpOp::Eq => format!("(= {lhs} {rhs})"),
        CmpOp::Ne => format!("(not (= {lhs} {rhs}))"),
        CmpOp::Lt => format!("(< {lhs} {rhs})"),
        CmpOp::Le => format!("(<= {lhs} {rhs})"),
        CmpOp::Gt => format!("(> {lhs} {rhs})"),
        CmpOp::Ge => format!("(>= {lhs} {rhs})"),
    }
}

pub(crate) fn fmt_linear_cmp(c: &LinearCmp, thread_suffix: &str) -> String {
    let lhs = fmt_linear_expr(&c.lhs, thread_suffix);
    let rhs = fmt_linear_expr(&c.rhs, thread_suffix);
    fmt_cmp_op(c.op, &lhs, &rhs)
}

pub(super) fn fmt_linear_cmp_by_set(c: &LinearCmp, suffix: &str, cloned: &BTreeSet<u32>) -> String {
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

pub(super) fn xor_swizzle_bits(swizzle: SwizzleKind) -> Option<u32> {
    match swizzle {
        SwizzleKind::Linear | SwizzleKind::Pad16B => None,
        SwizzleKind::Xor32B => Some(1),
        SwizzleKind::Xor64B => Some(2),
        SwizzleKind::Xor128B => Some(3),
    }
}

pub(super) struct XorSwizzleDecomp {
    pub(super) binders: Vec<String>,
    pub(super) constraints: Vec<String>,
    pub(super) phys_expr: String,
}

/// Pure 1/2/3-bit Euclidean XOR decomposition for `base ^ ((row & mask) << 4)` with zero
/// `div`/`mod` operators, shared by top-level `QF_LIA` and quantified `LIA` writers.
pub(super) fn build_xor_swizzle_decomp(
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BitAtom {
    Zero,
    One,
    Var(u32, VarScope),
}

fn fmt_var_opt(vid: u32, scope: VarScope, suffix: &str, cloned: Option<&BTreeSet<u32>>) -> String {
    let use_sfx = match cloned {
        Some(set) => set.contains(&vid),
        None => !matches!(scope, VarScope::WorldUniform | VarScope::CtaUniform),
    };
    if use_sfx {
        format!("v_{vid}{suffix}")
    } else {
        format!("v_{vid}")
    }
}

pub(super) fn extract_mixed_radix_bits(
    e: &LinearExpr,
    unit: i64,
    bits: u32,
    require_nonneg_q: bool,
    vars: &VarTable,
) -> Option<(LinearExpr, Vec<BitAtom>, i64)> {
    let period = unit.checked_shl(bits)?;
    let q_const = e.constant.div_euclid(period);
    let rem_const = e.constant.rem_euclid(period);
    let const_digits = rem_const.div_euclid(unit);
    let sub_rem = rem_const.rem_euclid(unit);

    let mut slots: Vec<Option<(u32, VarScope)>> = vec![None; bits as usize];
    let mut q_terms = Vec::new();
    for t in &e.terms {
        if t.coeff.rem_euclid(period) == 0 {
            q_terms.push(LinearTerm {
                coeff: t.coeff.div_euclid(period),
                var_id: t.var_id,
                scope: t.scope,
            });
            continue;
        }
        if t.coeff <= 0 || vars.var_bounds(t.var_id) != Some((0, 1)) {
            return None;
        }
        let mut matched_bit: Option<usize> = None;
        for b in 0..bits {
            if t.coeff == (unit << b) {
                matched_bit = Some(b as usize);
                break;
            }
        }
        let b = matched_bit?;
        if ((const_digits >> b) & 1) != 0 || slots[b].is_some() {
            return None;
        }
        slots[b] = Some((t.var_id, t.scope));
    }
    let q_expr = LinearExpr {
        terms: q_terms,
        constant: q_const,
    };
    if require_nonneg_q && !vars.expr_is_provably_nonneg(&q_expr) {
        return None;
    }
    let mut atoms = Vec::with_capacity(bits as usize);
    for (b, slot) in slots.into_iter().enumerate() {
        let atom = match slot {
            Some((vid, scope)) => BitAtom::Var(vid, scope),
            None => {
                if ((const_digits >> b) & 1) != 0 {
                    BitAtom::One
                } else {
                    BitAtom::Zero
                }
            }
        };
        atoms.push(atom);
    }
    Some((q_expr, atoms, sub_rem))
}

fn try_closed_form_xor_swizzle_expr(
    byte_offset: &LinearExpr,
    swizzle: SwizzleKind,
    swizzle_row: &Option<LinearExpr>,
    vars: &VarTable,
    suffix: &str,
    cloned: Option<&BTreeSet<u32>>,
) -> Option<String> {
    let bits = xor_swizzle_bits(swizzle)?;
    let row_e = swizzle_row.as_ref()?;
    if !vars.expr_is_provably_nonneg(byte_offset) {
        return None;
    }
    let period = 16i64 << bits;
    let (q_expr, c_atoms, sub_rem) = extract_mixed_radix_bits(byte_offset, 16, bits, true, vars)?;
    let (_, r_atoms, _) = extract_mixed_radix_bits(row_e, 1, bits, false, vars)?;

    let mut parts = Vec::with_capacity(bits as usize + 2);
    if q_expr.constant != 0 || !q_expr.terms.is_empty() {
        parts.push(format!(
            "(* {period} {})",
            fmt_linear_expr_opt(&q_expr, suffix, cloned)
        ));
    }
    for b in 0..(bits as usize) {
        let byte_w = 16i64 << b;
        match (c_atoms[b], r_atoms[b]) {
            (BitAtom::Zero, BitAtom::Zero) | (BitAtom::One, BitAtom::One) => {}
            (BitAtom::Zero, BitAtom::One) | (BitAtom::One, BitAtom::Zero) => {
                parts.push(fmt_int(byte_w));
            }
            (BitAtom::Zero, BitAtom::Var(v, s)) | (BitAtom::Var(v, s), BitAtom::Zero) => {
                parts.push(format!(
                    "(* {byte_w} {})",
                    fmt_var_opt(v, s, suffix, cloned)
                ));
            }
            (BitAtom::One, BitAtom::Var(v, s)) | (BitAtom::Var(v, s), BitAtom::One) => {
                parts.push(format!(
                    "(* {byte_w} (- 1 {}))",
                    fmt_var_opt(v, s, suffix, cloned)
                ));
            }
            (BitAtom::Var(u, _), BitAtom::Var(v, _)) if u == v => {}
            (BitAtom::Var(u, su), BitAtom::Var(v, sv)) => {
                parts.push(format!(
                    "(* {byte_w} (ite (= {} {}) 0 1))",
                    fmt_var_opt(u, su, suffix, cloned),
                    fmt_var_opt(v, sv, suffix, cloned)
                ));
            }
        }
    }
    if sub_rem != 0 {
        parts.push(fmt_int(sub_rem));
    }
    Some(join_sum(parts))
}

/// Emits exact pure-`QF_LIA` physical shared-memory byte offset for `base ^ ((row & mask) << 4)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_physical_smem_byte_expr(
    out: &mut String,
    tag: &str,
    byte_offset: &LinearExpr,
    swizzle: SwizzleKind,
    swizzle_row: &Option<LinearExpr>,
    vars: &VarTable,
    suffix: &str,
    cloned: Option<&BTreeSet<u32>>,
) -> String {
    if let Some(closed) =
        try_closed_form_xor_swizzle_expr(byte_offset, swizzle, swizzle_row, vars, suffix, cloned)
    {
        return closed;
    }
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

/// Runs a non-incremental quantified `LIA` query against an already-vacuity-checked preamble
/// so Z3 engages its complete Presburger quantifier-elimination (`qe`) tactic.
pub(super) fn run_non_incremental_lia_query(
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

    let query_outcomes = run_solvers_parallel(solvers, |solver| {
        run_solver_statuses(solver, &query_script, false, timeout_ms, 1).map(|mut v| v.remove(0))
    });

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
