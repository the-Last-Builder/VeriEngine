//! Counted-loop trip-bound extraction, exact small-trip unrolling, and sound closed-form
//! recurrence summaries (idempotent `Max`/`Min`, additive/MMA folds with IEEE-754 RNE
//! stagnation and directed-rounding bounds, and coupled online-softmax `(m, l, o)` invariants).

use super::domain::{BlockState, FloatInterval, IntRange, RegVal, SmemSummary, range_abs_max};
use super::error::ErrorEnvelope;
use super::softmax::{
    SoftmaxAccumMeta, SoftmaxDenomMeta, attach_coupled_softmax_tags, try_detect_softmax_recurrence,
};
use super::transfer::{
    TransferCtx, collect_dst_reg_names, eval_float_operand, eval_minmax_est,
    eval_mma_dot_unrounded, eval_mma_subnormal_abs, eval_real_mul_unrounded,
    eval_wgmma_dot_unrounded, eval_wgmma_subnormal_abs, inst_float_format, is_float_inst,
    transfer_inst, wrap_float_reg,
};
use crate::hw_numerics::{
    Dy, FloatFormat, FloatRoundMode, MAX_MANTISSA_BITS, mma_step_error, wgmma_step_error,
};
use crate::ptx::VarTable;
use crate::ptx::ast::{MmaDescriptor, Operand, PtxInst, WgmmaDescriptor};
use crate::ptx::cfg::{CanonicalLoopShape, Cfg, Terminator};
use crate::ptx::lower::LoopHeaderMeta;
use crate::ptx::sym::{expr_sub, expr_subst_var};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use verikernel_core::ir::{CmpOp, DType, LinearExpr};

/// Exact unrolling threshold: loops with `max_trips <= EXACT_UNROLL_LIMIT` are iterated directly
/// for zero-loss interval accuracy across arbitrary loop bodies.
const EXACT_UNROLL_LIMIT: u64 = 32;

/// Statically derived `[min_trips, max_trips]` bounds for a canonical natural loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LoopTripBounds {
    pub(super) min_trips: u64,
    pub(super) max_trips: Option<u64>,
}

/// Summary produced for a canonical natural loop ready to feed `exit_bb` and the diagnostic pass.
pub(super) struct LoopSummaryResult {
    /// Block-entry states inside `loop_nodes` (sound union across all iterations).
    pub(super) inner_states: BTreeMap<usize, BlockState>,
    /// Sound state reaching `exit_bb`.
    pub(super) exit_state: Option<BlockState>,
    /// True iff all internal worklist evaluations converged within budget.
    pub(super) converged: bool,
}

/// Extracts conservative `[min_trips, max_trips]` bounds for a canonical loop header.
pub(super) fn extract_loop_trip_bounds(
    header_bb: usize,
    cfg: &Cfg,
    meta: Option<&LoopHeaderMeta>,
    vars: &VarTable,
    clamp_raw_lower: &BTreeMap<u32, LinearExpr>,
) -> LoopTripBounds {
    let min_trips = match cfg.loop_shapes.get(&header_bb) {
        Some(CanonicalLoopShape::BottomTested {
            header_has_exit: false,
            ..
        }) => 1,
        Some(
            CanonicalLoopShape::PreTested { .. }
            | CanonicalLoopShape::BottomTested {
                header_has_exit: true,
                ..
            },
        ) => {
            if let Some(m) = meta
                && loop_executes_at_least_once(m, vars, clamp_raw_lower)
            {
                1
            } else {
                0
            }
        }
        _ => 0,
    };

    let max_trips = meta
        .and_then(|m| extract_max_trips(m, vars, clamp_raw_lower))
        .map(|t| t.max(min_trips));

    LoopTripBounds {
        min_trips,
        max_trips,
    }
}

/// Checks whether a canonical loop header is guaranteed to execute at least 1 iteration from
/// static `VarTable` bounds (`init < limit` or `init <= limit`).
pub(super) fn loop_executes_at_least_once(
    meta: &LoopHeaderMeta,
    vars: &VarTable,
    clamp_raw_lower: &BTreeMap<u32, LinearExpr>,
) -> bool {
    let Some(cond) = &meta.cond else {
        return false;
    };
    if meta.induction_vars.is_empty() {
        return false;
    }
    for (init_e, step, iv_id) in meta.induction_vars.values() {
        if *step <= 0 {
            continue;
        }
        // Clamped non-negative init `max(qv + c, 0)` where `c <= 0`, `qv >= 0` against `iv <= qv` / `iv < qv + 1`.
        if init_e.constant == 0
            && init_e.terms.len() == 1
            && init_e.terms[0].coeff == 1
            && let Some(raw) = clamp_raw_lower.get(&init_e.terms[0].var_id)
            && raw.terms.len() == 1
            && raw.terms[0].coeff == 1
            && raw.constant <= 0
            && vars
                .get(raw.terms[0].var_id)
                .and_then(|v| v.min_val)
                .is_some_and(|mn| mn >= 0)
        {
            let qv = raw.terms[0].var_id;
            let lhs_iv = cond.lhs.constant == 0
                && cond.lhs.terms.len() == 1
                && cond.lhs.terms[0].var_id == *iv_id
                && cond.lhs.terms[0].coeff == 1;
            let rhs_q = cond.rhs.terms.len() == 1
                && cond.rhs.terms[0].var_id == qv
                && cond.rhs.terms[0].coeff == 1;
            if lhs_iv
                && rhs_q
                && ((cond.op == CmpOp::Le && cond.rhs.constant >= 0)
                    || (cond.op == CmpOp::Lt && cond.rhs.constant >= 1))
            {
                return true;
            }
        }
        let lhs_init = expr_subst_var(&cond.lhs, *iv_id, init_e);
        let rhs_init = expr_subst_var(&cond.rhs, *iv_id, init_e);
        let diff = expr_sub(&rhs_init, &lhs_init);
        match cond.op {
            CmpOp::Lt if vars.expr_min_val(&diff).is_some_and(|m| m >= 1) => return true,
            CmpOp::Le if vars.expr_min_val(&diff).is_some_and(|m| m >= 0) => return true,
            _ => {}
        }
    }
    false
}

fn extract_max_trips(
    meta: &LoopHeaderMeta,
    vars: &VarTable,
    clamp_raw_lower: &BTreeMap<u32, LinearExpr>,
) -> Option<u64> {
    let cond = meta.cond.as_ref()?;
    let mut best: Option<u64> = None;

    for (init_e, step, iv_id) in meta.induction_vars.values() {
        if *step == 0 {
            continue;
        }
        let diff_lr = expr_sub(&cond.lhs, &cond.rhs);
        let iv_coeff: i64 = diff_lr
            .terms
            .iter()
            .filter(|t| t.var_id == *iv_id)
            .map(|t| t.coeff)
            .sum();
        if iv_coeff == 0 {
            continue;
        }

        if cond.op == CmpOp::Ne {
            let Some(step_eff) = iv_coeff.checked_mul(*step) else {
                continue;
            };
            let diff_init = expr_subst_var(&diff_lr, *iv_id, init_e);
            let step_abs = step_eff.unsigned_abs();
            let step_abs_i64 = step_eff.abs();
            let aligned = step_abs_i64 > 0
                && diff_init.constant.rem_euclid(step_abs_i64) == 0
                && diff_init.terms.iter().all(|t| {
                    let mult = vars.get(t.var_id).and_then(|v| v.multiple_of).unwrap_or(1);
                    t.coeff
                        .checked_mul(mult)
                        .is_some_and(|c| c.rem_euclid(step_abs_i64) == 0)
                });
            if !aligned {
                continue;
            }
            let gap_expr = if step_eff > 0 {
                if !vars.expr_max_val(&diff_init).is_some_and(|hi| hi <= 0) {
                    continue;
                }
                let zero = LinearExpr {
                    terms: Vec::new(),
                    constant: 0,
                };
                expr_sub(&zero, &diff_init)
            } else {
                if !vars.expr_min_val(&diff_init).is_some_and(|lo| lo >= 0) {
                    continue;
                }
                diff_init
            };
            let Some(max_gap) = expr_max_val_with_clamps(&gap_expr, vars, clamp_raw_lower) else {
                continue;
            };
            let trips = if max_gap < 0 {
                1
            } else {
                ((max_gap as u64) / step_abs).saturating_add(1)
            };
            best = Some(match best {
                Some(cur) => cur.min(trips),
                None => trips,
            });
            continue;
        }

        let (strict, gap_expr, step_abs) = if *step > 0 {
            if iv_coeff == 1 && matches!(cond.op, CmpOp::Lt | CmpOp::Le) {
                let lhs_init = expr_subst_var(&cond.lhs, *iv_id, init_e);
                let rhs_init = expr_subst_var(&cond.rhs, *iv_id, init_e);
                (
                    cond.op == CmpOp::Lt,
                    expr_sub(&rhs_init, &lhs_init),
                    *step as u64,
                )
            } else if iv_coeff == -1 && matches!(cond.op, CmpOp::Gt | CmpOp::Ge) {
                let lhs_init = expr_subst_var(&cond.lhs, *iv_id, init_e);
                let rhs_init = expr_subst_var(&cond.rhs, *iv_id, init_e);
                (
                    cond.op == CmpOp::Gt,
                    expr_sub(&lhs_init, &rhs_init),
                    *step as u64,
                )
            } else {
                continue;
            }
        } else {
            let sa = step.unsigned_abs();
            if iv_coeff == 1 && matches!(cond.op, CmpOp::Gt | CmpOp::Ge) {
                let lhs_init = expr_subst_var(&cond.lhs, *iv_id, init_e);
                let rhs_init = expr_subst_var(&cond.rhs, *iv_id, init_e);
                (cond.op == CmpOp::Gt, expr_sub(&lhs_init, &rhs_init), sa)
            } else if iv_coeff == -1 && matches!(cond.op, CmpOp::Lt | CmpOp::Le) {
                let lhs_init = expr_subst_var(&cond.lhs, *iv_id, init_e);
                let rhs_init = expr_subst_var(&cond.rhs, *iv_id, init_e);
                (cond.op == CmpOp::Lt, expr_sub(&rhs_init, &lhs_init), sa)
            } else {
                continue;
            }
        };

        let Some(max_gap) = expr_max_val_with_clamps(&gap_expr, vars, clamp_raw_lower) else {
            continue;
        };
        let trips = if strict {
            if max_gap <= 0 {
                0
            } else {
                (max_gap as u64).div_ceil(step_abs)
            }
        } else if max_gap < 0 {
            0
        } else {
            ((max_gap as u64) / step_abs).saturating_add(1)
        };
        best = Some(match best {
            Some(cur) => cur.min(trips),
            None => trips,
        });
    }
    best
}

/// Computes an upper bound on `expr`, sharpening `-clamp_var` via `clamp_var >= raw` when
/// `clamp_var = max(raw, 0)` (e.g. sliding-window `r1 - max(r1 - 7, 0) <= 7`).
fn expr_max_val_with_clamps(
    expr: &LinearExpr,
    vars: &VarTable,
    clamp_raw_lower: &BTreeMap<u32, LinearExpr>,
) -> Option<i64> {
    let direct = vars.expr_max_val(expr);
    let mut tightened = expr.duplicate();
    let mut changed = false;
    for t in &expr.terms {
        if t.coeff < 0
            && let Some(raw) = clamp_raw_lower.get(&t.var_id)
        {
            tightened = expr_subst_var(&tightened, t.var_id, raw);
            changed = true;
        }
    }
    let from_clamp = if changed {
        vars.expr_max_val(&tightened)
    } else {
        None
    };
    match (direct, from_clamp) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

/// Evaluates a canonical natural loop (including nested inner loops) starting from `pre_header`,
/// returning sound block-entry states for `loop_nodes` and the post-loop exit state.
pub(super) fn summarize_natural_loop(
    header_bb: usize,
    loop_nodes: &BTreeSet<usize>,
    pre_header: &BlockState,
    ctx: &TransferCtx<'_>,
) -> LoopSummaryResult {
    let cfg = &ctx.lowered.cfg;
    let meta = ctx.lowered.sites.loop_headers.get(&header_bb);
    let trips = extract_loop_trip_bounds(
        header_bb,
        cfg,
        meta,
        &ctx.lowered.var_table,
        &ctx.lowered.sites.clamp_raw_lower,
    );
    let (exit_bb, header_has_exit) = match cfg.loop_shapes.get(&header_bb) {
        Some(CanonicalLoopShape::PreTested { exit_bb }) => (Some(*exit_bb), true),
        Some(CanonicalLoopShape::BottomTested {
            exit_bb,
            header_has_exit,
            ..
        }) => (Some(*exit_bb), *header_has_exit),
        _ => (None, false),
    };

    // Seed induction-variable integer ranges on a copy of `pre_header`.
    let mut seeded_pre = pre_header.clone();
    if let Some(m) = meta {
        for (reg, (_, _, iv_id)) in &m.induction_vars {
            if let Some((lo, hi)) = ctx.lowered.var_table.var_bounds(*iv_id) {
                seeded_pre
                    .int_ranges
                    .insert(reg.clone(), IntRange::new(i128::from(lo), i128::from(hi)));
            }
        }
    }

    // 1. Exact small-trip bounded iteration (`max_trips <= 32`) for zero-loss accuracy.
    if let Some(max_t) = trips.max_trips
        && max_t <= EXACT_UNROLL_LIMIT
    {
        return summarize_by_exact_unroll(
            header_bb,
            loop_nodes,
            exit_bb,
            header_has_exit,
            &seeded_pre,
            trips.min_trips,
            max_t,
            ctx,
        );
    }

    // 2. Large bounded or unbounded loop: closed-form recurrence summary + inductiveness verification.
    summarize_by_recurrence(
        header_bb,
        loop_nodes,
        exit_bb,
        header_has_exit,
        &seeded_pre,
        trips,
        ctx,
    )
}

#[allow(clippy::too_many_arguments)]
fn summarize_by_exact_unroll(
    header_bb: usize,
    loop_nodes: &BTreeSet<usize>,
    exit_bb: Option<usize>,
    header_has_exit: bool,
    pre_header: &BlockState,
    min_trips: u64,
    max_trips: u64,
    ctx: &TransferCtx<'_>,
) -> LoopSummaryResult {
    let mut inner_states: BTreeMap<usize, BlockState> = BTreeMap::new();
    let mut cur_in = pre_header.clone();
    let mut post_body_exit: Option<BlockState> = None;
    let mut converged = true;

    if max_trips == 0 {
        inner_states.insert(header_bb, pre_header.clone());
        let mut after_hdr = pre_header.clone();
        super::eval_block_and_term_taint(header_bb, &mut after_hdr, ctx);
        return LoopSummaryResult {
            inner_states,
            exit_state: Some(after_hdr),
            converged: true,
        };
    }

    for trip in 0..max_trips {
        let pass = eval_loop_body_once(header_bb, loop_nodes, exit_bb, &cur_in, ctx);
        converged &= pass.converged;
        for (bb, st) in pass.block_in {
            inner_states
                .entry(bb)
                .and_modify(|prev| *prev = BlockState::join(prev, &st))
                .or_insert(st);
        }
        if let Some(ex) = pass.exit_edge
            && (trip > 0 || !header_has_exit || min_trips == 0)
        {
            post_body_exit = Some(match post_body_exit {
                Some(prev) => BlockState::join(&prev, &ex),
                None => ex,
            });
        }
        let Some(next_back) = pass.back_edge else {
            break;
        };
        if header_has_exit {
            let mut after_hdr = next_back.clone();
            super::eval_block_and_term_taint(header_bb, &mut after_hdr, ctx);
            post_body_exit = Some(match post_body_exit {
                Some(prev) => BlockState::join(&prev, &after_hdr),
                None => after_hdr,
            });
        }
        if next_back == cur_in && trip + 1 >= min_trips.max(1) {
            break;
        }
        cur_in = next_back;
    }

    if min_trips == 0 && header_has_exit {
        let mut zero_exit = pre_header.clone();
        super::eval_block_and_term_taint(header_bb, &mut zero_exit, ctx);
        post_body_exit = Some(match post_body_exit {
            Some(prev) => BlockState::join(&prev, &zero_exit),
            None => zero_exit,
        });
    }

    // Attach coupled online-softmax quotient tags on verified `min_trips >= 1` loops even when
    // exact unrolling was used (`max_trips <= 32`), avoiding uncoupled sentinel/shift blowup.
    if min_trips >= 1
        && let Some(ex) = &mut post_body_exit
    {
        let trips = LoopTripBounds {
            min_trips,
            max_trips: Some(max_trips),
        };
        let modified = collect_modified_regs(loop_nodes, ctx);
        let recurrences = detect_loop_recurrences(
            header_bb,
            loop_nodes,
            pre_header,
            &inner_states,
            &modified,
            trips,
            ctx,
        );
        attach_coupled_softmax_tags(header_bb, ex, &recurrences, trips);
    }

    LoopSummaryResult {
        inner_states,
        exit_state: post_body_exit,
        converged,
    }
}

/// Rounding discipline for a closed-form additive/MMA recurrence fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FoldRounding {
    MmaF32Rz,
    ScalarRz,
    AllRn,
    Directed(FloatRoundMode),
}

/// Parameters describing a verified per-iteration additive/MMA recurrence step.
#[derive(Clone, Debug)]
pub(super) struct AdditiveFoldSpec {
    step_abs_sum: Dy,
    max_single_step_abs: Dy,
    every_step_non_neg: bool,
    every_step_non_pos: bool,
    delta_unbounded: BTreeSet<String>,
    delta_intrinsic_pos_inf: bool,
    delta_intrinsic_neg_inf: bool,
    delta_overflow_pos_inf: bool,
    delta_overflow_neg_inf: bool,
    delta_intrinsic_nan: bool,
    delta_overflow_nan: bool,
    steps_per_iter: u64,
    rounding: FoldRounding,
    fmt: FloatFormat,
    ftz: bool,
    is_mma: bool,
    extra_step_rel: Dy,
    extra_step_abs: Dy,
    allow_zero_int_init: bool,
    step_err_known: bool,
    step_ideal_lo: Dy,
    step_ideal_hi: Dy,
    step_mag_lo: Dy,
    step_mag_hi: Dy,
    max_step_mag_rel: Dy,
    max_step_mag_abs: Dy,
    every_step_ideal_non_neg: bool,
    every_step_ideal_non_pos: bool,
    every_step_cancellation_free: bool,
}

/// Classification of a loop-carried float register across one iteration of a natural loop.
#[derive(Clone, Debug)]
pub(super) enum LoopRecurrence {
    /// Register updated solely via `max(r, cand)` or `min(r, cand)` (valid for any `T`, even `None`).
    IdempotentMinMax {
        is_max: bool,
        nan_prop: bool,
        fmt: FloatFormat,
        ftz: bool,
        cand: Box<FloatInterval>,
    },
    /// Register updated solely via `add`/`fma`/`mad`/`mma.sync` in must-execute blocks.
    AdditiveFold(Box<AdditiveFoldSpec>),
    /// Interval only: optional tail steps cannot use a single tile's quantitative error tags.
    GuardedSoftmax { abs_max: Dy, denominator: bool },
    /// Coupled online-softmax denominator `l = l * alpha + prob` (`alpha in [0, 1]`, `prob >= 0`).
    OnlineSoftmaxDenom {
        prob_hi: Dy,
        prob_unbounded: BTreeSet<String>,
        valid_lb_one: bool,
        fmt: FloatFormat,
        ftz: bool,
        meta: Box<SoftmaxDenomMeta>,
    },
    /// Coupled online-softmax numerator `o = o * alpha + c` (`alpha in [0, 1]`, finite `c`).
    OnlineSoftmaxAccum {
        step_abs_max: Dy,
        unbounded: BTreeSet<String>,
        fmt: FloatFormat,
        ftz: bool,
        meta: Box<SoftmaxAccumMeta>,
    },
}

/// Computes blocks inside `loop_nodes` that strictly must execute on every back-edge iteration
/// (dominating every reachable latch of `header_bb`) and lie outside any nested inner loop.
fn must_exec_blocks(header_bb: usize, loop_nodes: &BTreeSet<usize>, cfg: &Cfg) -> BTreeSet<usize> {
    // 1. Collect blocks reachable from `header_bb` inside `loop_nodes` without re-entering `header_bb`.
    let mut reachable: BTreeSet<usize> = BTreeSet::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    if loop_nodes.contains(&header_bb) {
        reachable.insert(header_bb);
        queue.push_back(header_bb);
    }
    while let Some(bb) = queue.pop_front() {
        for succ in cfg.blocks[bb].successors() {
            if succ == header_bb || !loop_nodes.contains(&succ) {
                continue;
            }
            if reachable.insert(succ) {
                queue.push_back(succ);
            }
        }
    }

    let latches: Vec<usize> = reachable
        .iter()
        .copied()
        .filter(|&bb| cfg.back_edges.contains(&(bb, header_bb)))
        .collect();
    if latches.is_empty() {
        return BTreeSet::new();
    }

    // 2. Identify all blocks belonging to any nested inner loop inside `loop_nodes`.
    let mut nested_blocks: BTreeSet<usize> = BTreeSet::new();
    for (&other_hdr, other_nodes) in &cfg.loops {
        if other_hdr != header_bb && loop_nodes.contains(&other_hdr) {
            nested_blocks.extend(other_nodes.iter().copied());
        }
    }

    // 3. Build intra-loop predecessors (ignoring edges back into `header_bb` or exiting `loop_nodes`).
    let mut preds: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &bb in &reachable {
        for succ in cfg.blocks[bb].successors() {
            if succ == header_bb || !reachable.contains(&succ) {
                continue;
            }
            preds.entry(succ).or_default().push(bb);
        }
    }

    // 4. Iterative dominators inside `reachable` rooted at `header_bb`.
    let mut dom: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for &bb in &reachable {
        if bb == header_bb {
            let mut s = BTreeSet::new();
            s.insert(header_bb);
            dom.insert(bb, s);
        } else {
            dom.insert(bb, reachable.clone());
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &bb in &reachable {
            if bb == header_bb {
                continue;
            }
            let Some(p_list) = preds.get(&bb) else {
                continue;
            };
            let mut iter = p_list.iter();
            let Some(&first_p) = iter.next() else {
                continue;
            };
            let mut new_dom = dom.get(&first_p).cloned().unwrap_or_default();
            for &p in iter {
                if let Some(p_dom) = dom.get(&p) {
                    new_dom.retain(|n| p_dom.contains(n));
                }
            }
            new_dom.insert(bb);
            if dom.get(&bb) != Some(&new_dom) {
                dom.insert(bb, new_dom);
                changed = true;
            }
        }
    }

    // 5. Intersect `dom[latch]` over all latches and exclude nested-inner-loop blocks.
    let mut must = dom.get(&latches[0]).cloned().unwrap_or_default();
    for &l in &latches[1..] {
        if let Some(l_dom) = dom.get(&l) {
            must.retain(|n| l_dom.contains(n));
        }
    }
    must.retain(|n| !nested_blocks.contains(n));
    must
}

#[allow(clippy::too_many_arguments)]
fn summarize_by_recurrence(
    header_bb: usize,
    loop_nodes: &BTreeSet<usize>,
    exit_bb: Option<usize>,
    header_has_exit: bool,
    pre_header: &BlockState,
    trips: LoopTripBounds,
    ctx: &TransferCtx<'_>,
) -> LoopSummaryResult {
    let modified = collect_modified_regs(loop_nodes, ctx);
    let mut converged = true;

    // Run an initial probe pass from `pre_header` to discover candidate recurrences.
    let probe = eval_loop_body_once(header_bb, loop_nodes, exit_bb, pre_header, ctx);
    converged &= probe.converged;
    let mut recurrences = detect_loop_recurrences(
        header_bb,
        loop_nodes,
        pre_header,
        &probe.block_in,
        &modified,
        trips,
        ctx,
    );

    // Construct candidate post-T / header-invariant bounds from `recurrences` and run
    // widening for all non-summarized registers & shared memory, verifying inductiveness.
    let mut header_st = pre_header.clone();
    let mut exit_body_st = probe
        .back_edge
        .clone()
        .unwrap_or_else(|| pre_header.clone());

    apply_recurrence_bounds(&mut header_st, pre_header, &recurrences, trips, false);
    apply_recurrence_bounds(&mut exit_body_st, pre_header, &recurrences, trips, true);

    let mut final_inner = probe.block_in;
    let mut converged_rec = false;
    for _pass in 0..8 {
        let eval_pass = eval_loop_body_once(header_bb, loop_nodes, exit_bb, &header_st, ctx);
        converged &= eval_pass.converged;
        final_inner = eval_pass.block_in.clone();
        let Some(back_st) = eval_pass.back_edge else {
            converged_rec = true;
            break;
        };

        // Re-check recurrence operands under the widened `header_st` (post-fixpoint soundness gate).
        let rechecked = detect_loop_recurrences(
            header_bb,
            loop_nodes,
            pre_header,
            &eval_pass.block_in,
            &modified,
            trips,
            ctx,
        );
        let mut invalidated = Vec::new();
        for (reg, old_rec) in &recurrences {
            match rechecked.get(reg) {
                Some(new_rec) if recurrence_subsumed(new_rec, old_rec) => {}
                _ => invalidated.push(reg.clone()),
            }
        }
        for reg in invalidated {
            recurrences.remove(&reg);
        }

        let mut next_header = header_st.clone();
        let mut changed = false;
        // Widen all modified registers that do NOT have a verified closed-form recurrence.
        for reg in &modified {
            if recurrences.contains_key(reg) {
                continue;
            }
            match back_st.regs.get(reg) {
                Some(inc) => {
                    let updated = match header_st.regs.get(reg) {
                        Some(prev) => RegVal::widen_loop(prev, inc),
                        None => inc.clone(),
                    };
                    if next_header.regs.get(reg) != Some(&updated) {
                        next_header.regs.insert(reg.clone(), updated);
                        changed = true;
                    }
                }
                None => {
                    if header_st.regs.get(reg) != Some(&RegVal::Unknown)
                        && header_st.regs.contains_key(reg)
                    {
                        next_header.regs.insert(reg.clone(), RegVal::Unknown);
                        changed = true;
                    }
                }
            }
            match back_st.int_ranges.get(reg).copied() {
                Some(inc_i) => {
                    let updated = match header_st.int_ranges.get(reg).copied() {
                        Some(prev) => IntRange::widen_loop(prev, inc_i),
                        None => inc_i,
                    };
                    if next_header.int_ranges.get(reg) != Some(&updated) {
                        next_header.int_ranges.insert(reg.clone(), updated);
                        changed = true;
                    }
                }
                None => {
                    if next_header.int_ranges.remove(reg).is_some() {
                        changed = true;
                    }
                }
            }
        }
        // Preserve tags, cross-lane sets, predicates, square lower bounds, and smem across back-edge.
        let joined_aux = BlockState::widen_loop(&header_st, &back_st);
        if next_header.tags != joined_aux.tags {
            next_header.tags = joined_aux.tags;
            changed = true;
        }
        if next_header.from_cross_lane != joined_aux.from_cross_lane {
            next_header.from_cross_lane = joined_aux.from_cross_lane;
            changed = true;
        }
        if next_header.smem != joined_aux.smem {
            next_header.smem = joined_aux.smem;
            changed = true;
        }
        if next_header.inexact_preds != joined_aux.inexact_preds {
            next_header.inexact_preds = joined_aux.inexact_preds;
            changed = true;
        }
        if next_header.inexact_control != joined_aux.inexact_control {
            next_header.inexact_control = joined_aux.inexact_control;
            changed = true;
        }
        if next_header.sq_sum_lbs != joined_aux.sq_sum_lbs {
            next_header.sq_sum_lbs = joined_aux.sq_sum_lbs;
            changed = true;
        }
        if next_header.rsqrt_sq_lbs != joined_aux.rsqrt_sq_lbs {
            next_header.rsqrt_sq_lbs = joined_aux.rsqrt_sq_lbs;
            changed = true;
        }

        // Re-apply surviving verified closed-form summaries.
        apply_recurrence_bounds(&mut next_header, pre_header, &recurrences, trips, false);
        if next_header.inexact_control {
            next_header.clear_all_err_envelopes();
        }
        exit_body_st = back_st;
        apply_recurrence_bounds(&mut exit_body_st, pre_header, &recurrences, trips, true);
        if exit_body_st.inexact_control {
            exit_body_st.clear_all_err_envelopes();
        }

        if !changed && next_header == header_st {
            converged_rec = true;
            break;
        }
        header_st = next_header;
    }

    if !converged_rec {
        // Fail closed to top (`RegVal::Unknown` + tainted modified shared-memory slices) and run
        // one final sound body pass so inner states and exit state remain strictly over-approximating.
        recurrences.clear();
        for reg in &modified {
            header_st.regs.insert(reg.clone(), RegVal::Unknown);
            header_st.int_ranges.remove(reg);
            header_st.tags.remove(reg);
        }
        header_st.smem.taint_changed_slices(&pre_header.smem);
        let fallback_pass = eval_loop_body_once(header_bb, loop_nodes, exit_bb, &header_st, ctx);
        converged &= fallback_pass.converged;
        final_inner = fallback_pass.block_in;
        exit_body_st = fallback_pass.back_edge.unwrap_or(header_st);
    }

    // Finalize exit state from `exit_body_st` (and `pre_header` if `min_trips == 0`).
    let mut exit_state = if header_has_exit {
        let mut post_hdr = exit_body_st.clone();
        super::eval_block_and_term_taint(header_bb, &mut post_hdr, ctx);
        if trips.min_trips == 0 {
            let mut zero_hdr = pre_header.clone();
            super::eval_block_and_term_taint(header_bb, &mut zero_hdr, ctx);
            Some(BlockState::join(&zero_hdr, &post_hdr))
        } else {
            Some(post_hdr)
        }
    } else {
        Some(exit_body_st)
    };
    if let Some(ex) = &mut exit_state {
        apply_recurrence_bounds(ex, pre_header, &recurrences, trips, trips.min_trips >= 1);
        if ex.inexact_control {
            ex.clear_all_err_envelopes();
        } else if trips.min_trips >= 1 {
            attach_coupled_softmax_tags(header_bb, ex, &recurrences, trips);
        }
    }

    LoopSummaryResult {
        inner_states: final_inner,
        exit_state,
        converged,
    }
}

fn recurrence_subsumed(new_rec: &LoopRecurrence, old_rec: &LoopRecurrence) -> bool {
    match (new_rec, old_rec) {
        (
            LoopRecurrence::GuardedSoftmax {
                abs_max: a,
                denominator: da,
            },
            LoopRecurrence::GuardedSoftmax {
                abs_max: b,
                denominator: db,
            },
        ) => da == db && a <= b,
        (
            LoopRecurrence::IdempotentMinMax {
                is_max: m1,
                nan_prop: n1,
                fmt: f1,
                ftz: ftz1,
                cand: c1,
            },
            LoopRecurrence::IdempotentMinMax {
                is_max: m2,
                nan_prop: n2,
                fmt: f2,
                ftz: ftz2,
                cand: c2,
            },
        ) => m1 == m2 && n1 == n2 && f1 == f2 && ftz1 == ftz2 && float_interval_subsumed(c1, c2),
        (LoopRecurrence::AdditiveFold(a1), LoopRecurrence::AdditiveFold(a2)) => {
            a1.step_abs_sum <= a2.step_abs_sum
                && a1.max_single_step_abs <= a2.max_single_step_abs
                && (a1.every_step_non_neg || !a2.every_step_non_neg)
                && (a1.every_step_non_pos || !a2.every_step_non_pos)
                && a1.delta_unbounded.is_subset(&a2.delta_unbounded)
                && (!a1.delta_intrinsic_pos_inf || a2.delta_intrinsic_pos_inf)
                && (!a1.delta_intrinsic_neg_inf || a2.delta_intrinsic_neg_inf)
                && (!a1.delta_overflow_pos_inf
                    || a2.delta_overflow_pos_inf
                    || a2.delta_intrinsic_pos_inf)
                && (!a1.delta_overflow_neg_inf
                    || a2.delta_overflow_neg_inf
                    || a2.delta_intrinsic_neg_inf)
                && (!a1.delta_intrinsic_nan || a2.delta_intrinsic_nan)
                && (!a1.delta_overflow_nan || a2.delta_overflow_nan || a2.delta_intrinsic_nan)
                && a1.steps_per_iter == a2.steps_per_iter
                && a1.rounding == a2.rounding
                && a1.fmt == a2.fmt
                && (!a1.ftz || a2.ftz)
                && a1.is_mma == a2.is_mma
                && a1.extra_step_rel <= a2.extra_step_rel
                && a1.extra_step_abs <= a2.extra_step_abs
                && (a1.step_err_known || !a2.step_err_known)
                && (!a2.step_err_known
                    || (a1.step_ideal_lo >= a2.step_ideal_lo
                        && a1.step_ideal_hi <= a2.step_ideal_hi
                        && a1.step_mag_lo >= a2.step_mag_lo
                        && a1.step_mag_hi <= a2.step_mag_hi
                        && a1.max_step_mag_rel <= a2.max_step_mag_rel
                        && a1.max_step_mag_abs <= a2.max_step_mag_abs
                        && (a1.every_step_ideal_non_neg || !a2.every_step_ideal_non_neg)
                        && (a1.every_step_ideal_non_pos || !a2.every_step_ideal_non_pos)
                        && (a1.every_step_cancellation_free || !a2.every_step_cancellation_free)))
        }
        (
            LoopRecurrence::OnlineSoftmaxDenom {
                prob_hi: p1,
                prob_unbounded: u1,
                valid_lb_one: v1,
                fmt: f1,
                ftz: ftz1,
                meta: m1,
            },
            LoopRecurrence::OnlineSoftmaxDenom {
                prob_hi: p2,
                prob_unbounded: u2,
                valid_lb_one: v2,
                fmt: f2,
                ftz: ftz2,
                meta: m2,
            },
        ) => {
            *p1 <= *p2
                && (*v1 || !*v2)
                && u1.is_subset(u2)
                && f1 == f2
                && ftz1 == ftz2
                && m1.m_new == m2.m_new
                && m1.ex2_fmt == m2.ex2_fmt
                && (!m1.ex2_ftz || m2.ex2_ftz)
                && (m1.zero_init || !m2.zero_init)
                && m1.u_acc_l <= m2.u_acc_l
                && m1.eta_acc_l <= m2.eta_acc_l
                && match (m1.log2e_scale_rel, m2.log2e_scale_rel) {
                    (None, None) => true,
                    (Some(r1), Some(r2)) => r1 <= r2,
                    _ => false,
                }
                && m1.tile_keys <= m2.tile_keys
                && m1.rowsum_depth <= m2.rowsum_depth
                && match (m1.score_eps_s, m2.score_eps_s) {
                    (_, None) => true,
                    (Some(e1), Some(e2)) => e1 <= e2,
                    (None, Some(_)) => false,
                }
        }
        (
            LoopRecurrence::OnlineSoftmaxAccum {
                step_abs_max: s1,
                unbounded: u1,
                fmt: f1,
                ftz: ftz1,
                meta: m1,
            },
            LoopRecurrence::OnlineSoftmaxAccum {
                step_abs_max: s2,
                unbounded: u2,
                fmt: f2,
                ftz: ftz2,
                meta: m2,
            },
        ) => {
            *s1 <= *s2
                && u1.is_subset(u2)
                && f1 == f2
                && ftz1 == ftz2
                && m1.m_new == m2.m_new
                && (m1.zero_init || !m2.zero_init)
                && m1.u_p <= m2.u_p
                && m1.eta_p_cast <= m2.eta_p_cast
                && m1.u_scale <= m2.u_scale
                && m1.eta_scale <= m2.eta_scale
                && m1.pv_steps_per_tile <= m2.pv_steps_per_tile
                && m1.rho_step <= m2.rho_step
                && m1.eta_step <= m2.eta_step
                && match (m1.v_bounds, m2.v_bounds) {
                    (_, None) => true,
                    (Some((lo1, hi1, ev1)), Some((lo2, hi2, ev2))) => {
                        lo1 >= lo2 && hi1 <= hi2 && ev1 <= ev2
                    }
                    (None, Some(_)) => false,
                }
        }
        _ => false,
    }
}

fn float_interval_subsumed(inner: &FloatInterval, outer: &FloatInterval) -> bool {
    if (inner.intrinsic_nan && !outer.intrinsic_nan)
        || (inner.overflow_nan && !(outer.overflow_nan || outer.intrinsic_nan))
        || (inner.intrinsic_pos_inf && !outer.intrinsic_pos_inf)
        || (inner.overflow_pos_inf && !(outer.overflow_pos_inf || outer.intrinsic_pos_inf))
        || (inner.intrinsic_neg_inf && !outer.intrinsic_neg_inf)
        || (inner.overflow_neg_inf && !(outer.overflow_neg_inf || outer.intrinsic_neg_inf))
        || !inner.unbounded_params.is_subset(&outer.unbounded_params)
    {
        return false;
    }
    let ex2_ok = match (
        inner.ex2_pos_inf_min_ideal_exp,
        outer.ex2_pos_inf_min_ideal_exp,
    ) {
        (_, None) => true,
        (Some(iz), Some(oz)) => iz >= oz,
        (None, Some(_)) => false,
    };
    if !ex2_ok {
        return false;
    }
    let err_ok = match (inner.err, outer.err) {
        (_, None) => true,
        (Some(ie), Some(oe)) => ErrorEnvelope::subsumed(ie, oe),
        (None, Some(_)) => false,
    };
    if !err_ok {
        return false;
    }
    match (inner.finite_range, outer.finite_range) {
        (None, _) => true,
        (Some((il, ih)), Some((ol, oh))) => il >= ol && ih <= oh,
        (Some(_), None) => false,
    }
}

fn pre_header_float_est(
    pre_header: &BlockState,
    reg: &str,
    fmt: FloatFormat,
    allow_zero_int: bool,
) -> Option<FloatInterval> {
    if let Some(est) = pre_header
        .regs
        .get(reg)
        .and_then(|rv| rv.as_float_interval(fmt))
    {
        return Some(est);
    }
    if fmt == FloatFormat::F16
        && allow_zero_int
        && pre_header.int_ranges.get(reg) == Some(&IntRange { lo: 0, hi: 0 })
    {
        return Some(FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO));
    }
    None
}

fn apply_recurrence_bounds(
    target: &mut BlockState,
    pre_header: &BlockState,
    recurrences: &BTreeMap<String, LoopRecurrence>,
    trips: LoopTripBounds,
    at_exit: bool,
) {
    let min_t = if at_exit { trips.min_trips } else { 0 };
    for (reg, rec) in recurrences {
        let computed = match rec {
            LoopRecurrence::GuardedSoftmax {
                abs_max,
                denominator,
            } => {
                let lo = if *denominator {
                    if min_t > 0 { Dy::ONE } else { Dy::ZERO }
                } else {
                    abs_max.neg()
                };
                let mut est = FloatInterval::finite_interval(lo, *abs_max);
                est.err = None;
                wrap_float_reg(FloatFormat::F32, est)
            }
            LoopRecurrence::IdempotentMinMax {
                is_max,
                nan_prop,
                fmt,
                ftz,
                cand,
            } => {
                let Some(r0) = pre_header_float_est(pre_header, reg, *fmt, false) else {
                    continue;
                };
                let after_one = eval_minmax_est(&r0, cand, *is_max, *nan_prop, *fmt, *ftz);
                let est = if min_t >= 1 {
                    after_one
                } else {
                    FloatInterval::join(&r0, &after_one)
                };
                wrap_float_reg(*fmt, est)
            }
            LoopRecurrence::AdditiveFold(spec) => {
                let Some(max_t) = trips.max_trips else {
                    continue;
                };
                let Some(r0) =
                    pre_header_float_est(pre_header, reg, spec.fmt, spec.allow_zero_int_init)
                else {
                    continue;
                };
                let est = compute_additive_fold_bound(&r0, min_t, max_t, spec);
                wrap_float_reg(spec.fmt, est)
            }
            LoopRecurrence::OnlineSoftmaxDenom {
                prob_hi,
                prob_unbounded,
                valid_lb_one,
                fmt,
                ftz,
                ..
            } => {
                let Some(max_t) = trips.max_trips else {
                    continue;
                };
                let Some(r0) = pre_header_float_est(pre_header, reg, *fmt, false) else {
                    continue;
                };
                let (_, eta) = fmt.round_error(FloatRoundMode::Rn, *ftz);
                let r0_hi = r0.finite_range.map_or(Dy::ZERO, |(_, h)| h.max(Dy::ZERO));
                let t_dy = Dy::normalize(i128::from(max_t), 0);
                let hi = r0_hi.add_up(Dy::from_int(2).mul_up(t_dy).mul_up(prob_hi.add_up(eta)));
                let lo = if *valid_lb_one {
                    if min_t >= 1 {
                        Dy::ONE
                    } else {
                        r0.finite_range
                            .map_or(Dy::ZERO, |(l, _)| l.max(Dy::ZERO).min(Dy::ONE))
                    }
                } else {
                    Dy::ZERO
                };
                let mut est = FloatInterval::finite_interval(lo, hi.max(lo));
                est.err = None; // Populated soundly by `attach_coupled_softmax_tags` at exit.
                est.unbounded_params = r0.unbounded_params.union(prob_unbounded).cloned().collect();
                wrap_float_reg(
                    *fmt,
                    est.clamp_to_format_overflow(*fmt, FloatRoundMode::Rn, false),
                )
            }
            LoopRecurrence::OnlineSoftmaxAccum {
                step_abs_max,
                unbounded,
                fmt,
                ftz,
                ..
            } => {
                let Some(max_t) = trips.max_trips else {
                    continue;
                };
                let Some(r0) = pre_header_float_est(pre_header, reg, *fmt, false) else {
                    continue;
                };
                let (_, eta) = fmt.round_error(FloatRoundMode::Rn, *ftz);
                let r0_mag = r0
                    .finite_range
                    .map_or(Dy::ZERO, |(l, h)| range_abs_max(l, h));
                let t_dy = Dy::normalize(i128::from(max_t), 0);
                let hi = r0_mag.add_up(
                    Dy::from_int(2)
                        .mul_up(t_dy)
                        .mul_up(step_abs_max.add_up(eta)),
                );
                let mut est = FloatInterval::finite_interval(hi.neg(), hi);
                est.err = None; // Coupled quotient bound applied via `CoupledAccum` tag at `div`/`mul`.
                est.unbounded_params = r0.unbounded_params.union(unbounded).cloned().collect();
                wrap_float_reg(
                    *fmt,
                    est.clamp_to_format_overflow(*fmt, FloatRoundMode::Rn, false),
                )
            }
        };
        target.regs.insert(reg.clone(), computed);
    }
}

fn compute_additive_fold_bound(
    r0: &FloatInterval,
    min_t: u64,
    max_t: u64,
    spec: &AdditiveFoldSpec,
) -> FloatInterval {
    let r0_eff = if spec.ftz {
        let flushed = r0.clone().apply_input_ftz(spec.fmt, true);
        if min_t >= 1 {
            flushed
        } else {
            FloatInterval::join(r0, &flushed)
        }
    } else {
        r0.clone()
    };
    let r0 = &r0_eff;
    let unbounded_params: BTreeSet<String> = r0
        .unbounded_params
        .union(&spec.delta_unbounded)
        .cloned()
        .collect();
    let mut out = FloatInterval {
        finite_range: None,
        intrinsic_pos_inf: r0.intrinsic_pos_inf || spec.delta_intrinsic_pos_inf,
        intrinsic_neg_inf: r0.intrinsic_neg_inf || spec.delta_intrinsic_neg_inf,
        overflow_pos_inf: r0.overflow_pos_inf || spec.delta_overflow_pos_inf,
        overflow_neg_inf: r0.overflow_neg_inf || spec.delta_overflow_neg_inf,
        intrinsic_nan: r0.intrinsic_nan || spec.delta_intrinsic_nan,
        overflow_nan: r0.overflow_nan || spec.delta_overflow_nan,
        unbounded_params,
        is_neg_sentinel: false,
        ex2_pos_inf_min_ideal_exp: None,
        err: None,
    };
    if out.intrinsic_pos_inf && out.intrinsic_neg_inf {
        out.intrinsic_nan = true;
    } else if out.may_pos_inf() && out.may_neg_inf() {
        out.mark_overflow_nan();
    }
    let Some((r0_lo, r0_hi)) = r0.finite_range else {
        out.enforce_invariants();
        return out;
    };

    let r0_mag = range_abs_max(r0_lo, r0_hi);
    let t_max = Dy::normalize(i128::from(max_t), 0);
    let steps_per_iter = spec.steps_per_iter.max(1);
    let steps_per_iter_dy = Dy::normalize(i128::from(steps_per_iter), 0);
    let total_steps = max_t.saturating_mul(steps_per_iter);
    let total_steps_dy = Dy::normalize(i128::from(total_steps), 0);

    let mag = match spec.rounding {
        FoldRounding::MmaF32Rz | FoldRounding::ScalarRz => {
            // Towards-zero truncation never exceeds the exact real magnitude sum.
            r0_mag.add_up(t_max.mul_up(spec.step_abs_sum))
        }
        FoldRounding::AllRn => {
            let (u_rn, eta_rn) = spec.fmt.round_error_rn();
            let eff_u = u_rn.add_up(spec.extra_step_rel);
            let eff_eta = eta_rn.add_up(spec.extra_step_abs);
            let lin_mag = r0_mag.add_up(
                Dy::from_int(2)
                    .mul_up(total_steps_dy)
                    .mul_up(spec.max_single_step_abs.add_up(eff_eta)),
            );
            if total_steps <= 1_000_000 {
                let geom_mag = r0_mag
                    .add_up(
                        t_max.mul_up(spec.step_abs_sum.add_up(steps_per_iter_dy.mul_up(eff_eta))),
                    )
                    .mul_up(Dy::ONE.add_up(eff_u).pow_up(total_steps));
                geom_mag.min(lin_mag)
            } else {
                lin_mag
            }
        }
        FoldRounding::Directed(_) => {
            let (u_dir, eta_dir) = spec.fmt.round_error_rz();
            let eff_u = u_dir.add_up(spec.extra_step_rel);
            let eff_eta = eta_dir.add_up(spec.extra_step_abs);
            r0_mag
                .add_up(t_max.mul_up(spec.step_abs_sum.add_up(steps_per_iter_dy.mul_up(eff_eta))))
                .mul_up(Dy::ONE.add_up(eff_u).pow_up(total_steps))
        }
    };

    let (lo, hi) = if r0_lo >= Dy::ZERO && spec.every_step_non_neg {
        (r0_lo, mag)
    } else if r0_hi <= Dy::ZERO && spec.every_step_non_pos {
        (mag.neg(), r0_hi)
    } else {
        (mag.neg(), mag)
    };

    let final_mode = match spec.rounding {
        FoldRounding::MmaF32Rz | FoldRounding::AllRn => FloatRoundMode::Rn,
        FoldRounding::ScalarRz => FloatRoundMode::Rz,
        FoldRounding::Directed(m) => m,
    };
    out.finite_range = Some((lo.cap_down(MAX_MANTISSA_BITS), hi.cap_up(MAX_MANTISSA_BITS)));
    let mut final_out = out.clamp_to_format_overflow(spec.fmt, final_mode, false);

    // Closed-form N-step additive/MMA error envelope (`G_N = (1 + u_step)^N`).
    if final_out.is_strictly_finite()
        && spec.step_err_known
        && let Some(r0_e) = r0.err
    {
        let (u_step, eta_step) = if spec.is_mma {
            (spec.extra_step_rel, spec.extra_step_abs)
        } else {
            let (u_base, eta_base) = match spec.rounding {
                FoldRounding::AllRn => spec.fmt.round_error_rn(),
                FoldRounding::MmaF32Rz | FoldRounding::ScalarRz | FoldRounding::Directed(_) => {
                    spec.fmt.round_error_rz()
                }
            };
            (
                u_base.add_up(spec.extra_step_rel),
                eta_base.add_up(spec.extra_step_abs),
            )
        };
        let q = Dy::ONE.add_up(u_step);
        let g_n = q.pow_up(total_steps);
        let r_max = r0_e.mag_rel.max(spec.max_step_mag_rel);
        let e_rel_mag = g_n.mul_up(Dy::ONE.add_up(r_max)).sub_up(Dy::ONE);
        let e_abs_mag = g_n.mul_up(
            r0_e.mag_abs
                .add_up(total_steps_dy.mul_up(spec.max_step_mag_abs.add_up(eta_step))),
        );

        let t_min_dy = Dy::normalize(i128::from(min_t), 0);
        let ilo_min = r0_e
            .ideal_lo
            .add_down(t_min_dy.mul_down(spec.step_ideal_lo));
        let ilo_max = r0_e.ideal_lo.add_down(t_max.mul_down(spec.step_ideal_lo));
        let ideal_lo = ilo_min.min(ilo_max);
        let ihi_min = r0_e.ideal_hi.add_up(t_min_dy.mul_up(spec.step_ideal_hi));
        let ihi_max = r0_e.ideal_hi.add_up(t_max.mul_up(spec.step_ideal_hi));
        let ideal_hi = ihi_min.max(ihi_max);

        let mag_lo = r0_e.mag_lo.add_down(t_min_dy.mul_down(spec.step_mag_lo));
        let mag_hi = r0_e.mag_hi.add_up(t_max.mul_up(spec.step_mag_hi));
        let max_abs_err = e_rel_mag.mul_up(mag_hi).add_up(e_abs_mag);

        let same_sign = (r0_e.ideal_lo >= Dy::ZERO && spec.every_step_ideal_non_neg)
            || (r0_e.ideal_hi <= Dy::ZERO && spec.every_step_ideal_non_pos);
        let (exact_rel, exact_abs) = if same_sign
            && r0_e.is_cancellation_free_sign_definite()
            && spec.every_step_cancellation_free
        {
            (e_rel_mag, e_abs_mag)
        } else {
            (Dy::ZERO, max_abs_err)
        };
        final_out.err = Some(
            ErrorEnvelope {
                ideal_lo,
                ideal_hi,
                mag_lo,
                mag_hi,
                exact_rel,
                exact_abs,
                mag_rel: e_rel_mag,
                mag_abs: e_abs_mag,
                max_abs_err,
            }
            .tighten(),
        );
    }

    final_out
}

/// Inspects instructions in `loop_nodes` against `block_in` states to detect closed-form
/// recurrences (`IdempotentMinMax`, `OnlineSoftmaxDenom`, `OnlineSoftmaxAccum`, `AdditiveFold`).
fn detect_loop_recurrences(
    header_bb: usize,
    loop_nodes: &BTreeSet<usize>,
    pre_header: &BlockState,
    block_in: &BTreeMap<usize, BlockState>,
    modified: &BTreeSet<String>,
    trips: LoopTripBounds,
    ctx: &TransferCtx<'_>,
) -> BTreeMap<String, LoopRecurrence> {
    let cfg = &ctx.lowered.cfg;
    let must_exec = must_exec_blocks(header_bb, loop_nodes, cfg);
    let mut out = BTreeMap::new();

    // Collect every instruction writing each modified register inside `loop_nodes`.
    let mut writes: BTreeMap<String, Vec<(usize, &PtxInst)>> = BTreeMap::new();
    for &bb in loop_nodes {
        for inst in cfg.blocks[bb].insts(&ctx.lowered.entry) {
            if let Some(dst_op) = inst.operands.first() {
                for r in collect_dst_reg_names(dst_op) {
                    if modified.contains(r) {
                        writes.entry(r.to_string()).or_default().push((bb, inst));
                    }
                }
            }
        }
    }

    // Build exact per-block instruction pre-states by replaying `block_in[bb]`.
    let mut pre_inst_states: BTreeMap<(usize, u32), BlockState> = BTreeMap::new();
    for &bb in loop_nodes {
        let Some(mut st) = block_in.get(&bb).cloned() else {
            continue;
        };
        for inst in cfg.blocks[bb].insts(&ctx.lowered.entry) {
            pre_inst_states.insert((bb, inst.site_id), st.clone());
            transfer_inst(inst, &mut st, ctx);
        }
    }

    // Guarded unrolling: the first row's test repeats the loop test. Its fallthrough
    // therefore executes on every body entry, even though it is not a CFG dominator.
    let mut first_rows = BTreeSet::new();
    if cfg.loops.len() == 1
        && matches!(
            cfg.loop_shapes.get(&header_bb),
            Some(CanonicalLoopShape::PreTested { .. })
        )
        && let Some(cond) = ctx
            .lowered
            .sites
            .loop_headers
            .get(&header_bb)
            .and_then(|m| m.cond.as_ref())
    {
        for &bb in &must_exec {
            let block = &cfg.blocks[bb];
            if bb != header_bb
                && let Terminator::CondBranch {
                    guard, fallthrough, ..
                } = &block.term
                && guard.negated
                && let Some(test) = block.insts(&ctx.lowered.entry).last()
                && test.guard.is_none()
                && matches!(test.operands.first(), Some(Operand::Reg(dst)) if *dst == guard.pred_reg)
                && ctx.lowered.sites.setp_cmps.get(&test.site_id) == Some(cond)
            {
                first_rows.insert(*fallthrough);
            }
        }
    }

    // Pass 1: Detect `IdempotentMinMax` recurrences first so softmax denominator analysis can
    // verify whether `m_old` is a running `max` accumulator.
    for (reg, reg_writes) in &writes {
        if reg_writes.len() > 1
            && first_rows.contains(&reg_writes[0].0)
            && let Some(rec) =
                guarded_running_max(reg, reg_writes, &writes, pre_header, &pre_inst_states, ctx)
        {
            out.insert(reg.clone(), rec);
            continue;
        }
        if reg_writes.is_empty()
            || !pre_header.regs.contains_key(reg)
            || reg_writes.iter().any(|(_, i)| i.guard.is_some())
            || !reg_writes.iter().all(|(bb, _)| must_exec.contains(bb))
        {
            continue;
        }
        if let Some(rec) = try_detect_minmax_recurrence(
            reg,
            reg_writes,
            &writes,
            pre_header,
            &pre_inst_states,
            &must_exec,
            ctx,
        ) {
            out.insert(reg.clone(), rec);
        }
    }

    if trips.max_trips.is_none() {
        return out;
    }

    // Pass 2: Detect bounded-trip softmax and additive/MMA fold recurrences.
    let detected_minmax = out.clone();
    for (reg, reg_writes) in &writes {
        if reg_writes.len() > 1
            && first_rows.contains(&reg_writes[0].0)
            && let Some(rec) = guarded_softmax_bound(
                reg,
                reg_writes,
                &writes,
                pre_header,
                &pre_inst_states,
                &detected_minmax,
                modified,
                trips,
                ctx,
            )
        {
            out.insert(reg.clone(), rec);
            continue;
        }
        if out.contains_key(reg)
            || reg_writes.is_empty()
            || reg_writes.iter().any(|(_, i)| i.guard.is_some())
            || !reg_writes.iter().all(|(bb, _)| must_exec.contains(bb))
        {
            continue;
        }
        let has_init = pre_header.regs.contains_key(reg)
            || pre_header.int_ranges.get(reg) == Some(&IntRange { lo: 0, hi: 0 });
        if !has_init {
            continue;
        }

        if let Some(rec) = try_detect_softmax_recurrence(
            reg,
            reg_writes,
            &writes,
            pre_header,
            &pre_inst_states,
            &detected_minmax,
            modified,
            ctx,
        ) {
            out.insert(reg.clone(), rec);
            continue;
        }

        if let Some(rec) =
            try_detect_additive_recurrence(reg, reg_writes, pre_header, &pre_inst_states, ctx)
        {
            out.insert(reg.clone(), rec);
        }
    }

    out
}

/// Each optional update commits its own `max(m, score)` in the same straight-line
/// block. Joining the candidates bounds every prefix, including skipped tail rows.
fn guarded_running_max(
    reg: &str,
    updates: &[(usize, &PtxInst)],
    writes: &BTreeMap<String, Vec<(usize, &PtxInst)>>,
    pre: &BlockState,
    states: &BTreeMap<(usize, u32), BlockState>,
    ctx: &TransferCtx<'_>,
) -> Option<LoopRecurrence> {
    let fmt = FloatFormat::F32;
    let mut cand = None;
    let initial = pre_header_float_est(pre, reg, fmt, false)?;
    if !initial.is_strictly_finite() {
        return None;
    }
    for &(bb, mov) in updates {
        let [_, Operand::Reg(tmp)] = mov.operands.as_slice() else {
            return None;
        };
        let &[(src_bb, max)] = writes.get(tmp)?.as_slice() else {
            return None;
        };
        let [_, Operand::Reg(old), score] = max.operands.as_slice() else {
            return None;
        };
        if mov.guard.is_some()
            || mov.full_mnemonic() != "mov.f32"
            || src_bb != bb
            || max.site_id >= mov.site_id
            || max.guard.is_some()
            || max.full_mnemonic() != "max.f32"
            || old != reg
        {
            return None;
        }
        let st = states.get(&(bb, max.site_id))?;
        let score = eval_float_operand(score, fmt, st, ctx.spec_basis.as_ref());
        if !score.is_strictly_finite() || initial.finite_range?.1 > score.finite_range?.0 {
            return None;
        }
        cand = Some(match cand {
            None => score,
            Some(prev) => FloatInterval::join(&prev, &score),
        });
    }
    Some(LoopRecurrence::IdempotentMinMax {
        is_max: true,
        nan_prop: false,
        fmt,
        ftz: false,
        cand: Box::new(cand?),
    })
}

/// Reuse the scalar alpha/probability proofs independently at each FMA. The
/// required first update establishes `l >= 1`; optional updates preserve it
/// because either alpha or the probability covering the new max is one.
#[allow(clippy::too_many_arguments)]
fn guarded_softmax_bound(
    reg: &str,
    updates: &[(usize, &PtxInst)],
    writes: &BTreeMap<String, Vec<(usize, &PtxInst)>>,
    pre: &BlockState,
    states: &BTreeMap<(usize, u32), BlockState>,
    maxima: &BTreeMap<String, LoopRecurrence>,
    modified: &BTreeSet<String>,
    trips: LoopTripBounds,
    ctx: &TransferCtx<'_>,
) -> Option<LoopRecurrence> {
    let n = trips.max_trips?.checked_mul(updates.len() as u64)?;
    // For n <= 2^22, (1 + 2^-24)^n <= 1/(1 - n*2^-24) < 2.
    if n > 1 << 22 {
        return None;
    }
    let mut step = Dy::ZERO;
    let mut kind = None;
    for (idx, &(bb, inst)) in updates.iter().enumerate() {
        if inst.guard.is_some() || inst.full_mnemonic() != "fma.rn.f32" {
            return None;
        }
        let rec = try_detect_softmax_recurrence(
            reg,
            &[(bb, inst)],
            writes,
            pre,
            states,
            maxima,
            modified,
            ctx,
        )?;
        let (bound, denom) = match rec {
            LoopRecurrence::OnlineSoftmaxDenom {
                prob_hi,
                prob_unbounded,
                valid_lb_one: true,
                meta,
                ..
            } if meta.zero_init && prob_unbounded.is_empty() => {
                let st = states.get(&(bb, inst.site_id))?;
                let super::softmax::SoftmaxTag::MaxOf {
                    m_old: Some(old), ..
                } = st.tags.get(&meta.m_new)?
                else {
                    return None;
                };
                let commits = writes.get(old)?;
                let &[(max_bb, max)] = writes.get(&meta.m_new)?.as_slice() else {
                    return None;
                };
                if !matches!(
                    maxima.get(old),
                    Some(LoopRecurrence::IdempotentMinMax { is_max: true, .. })
                ) || max_bb != bb
                    || max.site_id >= inst.site_id
                    || commits.len() != updates.len()
                    || commits[idx].0 != bb
                    || commits[idx].1.site_id <= inst.site_id
                    || !matches!(commits[idx].1.operands.get(1), Some(Operand::Reg(src)) if src == &meta.m_new)
                {
                    return None;
                }
                (prob_hi, true)
            }
            LoopRecurrence::OnlineSoftmaxAccum {
                step_abs_max,
                unbounded,
                meta,
                ..
            } if meta.zero_init && unbounded.is_empty() => (step_abs_max, false),
            _ => return None,
        };
        if kind.replace(denom).is_some_and(|k| k != denom) {
            return None;
        }
        step = step.max(bound);
    }
    let (_, eta) = FloatFormat::F32.round_error(FloatRoundMode::Rn, false);
    let abs_max = Dy::normalize(i128::from(n), 1).mul_up(step.add_up(eta));
    if abs_max > Dy::normalize(1, 127) {
        return None;
    }
    Some(LoopRecurrence::GuardedSoftmax {
        abs_max,
        denominator: kind?,
    })
}

fn try_detect_minmax_recurrence(
    reg: &str,
    reg_writes: &[(usize, &PtxInst)],
    all_writes: &BTreeMap<String, Vec<(usize, &PtxInst)>>,
    pre_header: &BlockState,
    pre_inst_states: &BTreeMap<(usize, u32), BlockState>,
    must_exec: &BTreeSet<usize>,
    ctx: &TransferCtx<'_>,
) -> Option<LoopRecurrence> {
    if reg_writes.len() != 1 {
        return None;
    }
    let (bb, inst) = reg_writes[0];
    let (op_bb, op_inst) = if inst.opcode == "mov"
        && let Some(Operand::Reg(src)) = inst.operands.get(1)
        && let Some(src_writes) = all_writes.get(src)
        && src_writes.len() == 1
    {
        src_writes[0]
    } else {
        (bb, inst)
    };
    if !must_exec.contains(&op_bb) || op_inst.guard.is_some() {
        return None;
    }
    if !matches!(op_inst.opcode.as_str(), "max" | "min") || !is_float_inst(op_inst) {
        return None;
    }
    let fmt = inst_float_format(op_inst);
    pre_header_float_est(pre_header, reg, fmt, false)?;
    let st = pre_inst_states.get(&(op_bb, op_inst.site_id))?;
    let (a, b) = (op_inst.operands.get(1)?, op_inst.operands.get(2)?);
    let cand_op = if matches!(a, Operand::Reg(r) if r == reg) {
        b
    } else if matches!(b, Operand::Reg(r) if r == reg) {
        a
    } else {
        return None;
    };
    let cand = eval_float_operand(cand_op, fmt, st, ctx.spec_basis.as_ref());
    Some(LoopRecurrence::IdempotentMinMax {
        is_max: op_inst.opcode == "max",
        nan_prop: op_inst.has_modifier("NaN"),
        fmt,
        ftz: op_inst.has_modifier("ftz"),
        cand: Box::new(cand),
    })
}

/// Incremental accumulator for per-iteration step bounds inside [`try_detect_additive_recurrence`].
struct AdditiveFoldBuilder {
    step_abs_sum: Dy,
    max_single_step_abs: Dy,
    every_step_non_neg: bool,
    every_step_non_pos: bool,
    delta_unbounded: BTreeSet<String>,
    delta_intrinsic_pos_inf: bool,
    delta_intrinsic_neg_inf: bool,
    delta_overflow_pos_inf: bool,
    delta_overflow_neg_inf: bool,
    delta_intrinsic_nan: bool,
    delta_overflow_nan: bool,
    steps_per_iter: u64,
    ftz: bool,
    is_mma: bool,
    extra_step_rel: Dy,
    extra_step_abs: Dy,
    step_err_known: bool,
    step_ideal_lo: Dy,
    step_ideal_hi: Dy,
    step_mag_lo: Dy,
    step_mag_hi: Dy,
    max_step_mag_rel: Dy,
    max_step_mag_abs: Dy,
    every_step_ideal_non_neg: bool,
    every_step_ideal_non_pos: bool,
    every_step_cancellation_free: bool,
}

impl AdditiveFoldBuilder {
    fn new(is_mma: bool) -> Self {
        Self {
            step_abs_sum: Dy::ZERO,
            max_single_step_abs: Dy::ZERO,
            every_step_non_neg: true,
            every_step_non_pos: true,
            delta_unbounded: BTreeSet::new(),
            delta_intrinsic_pos_inf: false,
            delta_intrinsic_neg_inf: false,
            delta_overflow_pos_inf: false,
            delta_overflow_neg_inf: false,
            delta_intrinsic_nan: false,
            delta_overflow_nan: false,
            steps_per_iter: 0,
            ftz: false,
            is_mma,
            extra_step_rel: Dy::ZERO,
            extra_step_abs: Dy::ZERO,
            step_err_known: true,
            step_ideal_lo: Dy::ZERO,
            step_ideal_hi: Dy::ZERO,
            step_mag_lo: Dy::ZERO,
            step_mag_hi: Dy::ZERO,
            max_step_mag_rel: Dy::ZERO,
            max_step_mag_abs: Dy::ZERO,
            every_step_ideal_non_neg: true,
            every_step_ideal_non_pos: true,
            every_step_cancellation_free: true,
        }
    }

    fn observe_step(&mut self, step_est: &FloatInterval) {
        self.delta_unbounded
            .extend(step_est.unbounded_params.iter().cloned());
        self.delta_intrinsic_pos_inf |= step_est.intrinsic_pos_inf;
        self.delta_intrinsic_neg_inf |= step_est.intrinsic_neg_inf;
        self.delta_overflow_pos_inf |= step_est.overflow_pos_inf;
        self.delta_overflow_neg_inf |= step_est.overflow_neg_inf;
        self.delta_intrinsic_nan |= step_est.intrinsic_nan;
        self.delta_overflow_nan |= step_est.overflow_nan;
        if let Some((lo, hi)) = step_est.finite_range {
            let abs_max = range_abs_max(lo, hi);
            self.step_abs_sum = self.step_abs_sum.add_up(abs_max);
            self.max_single_step_abs = self.max_single_step_abs.max(abs_max);
            self.every_step_non_neg &=
                lo >= Dy::ZERO && !step_est.may_neg_inf() && step_est.not_nan();
            self.every_step_non_pos &=
                hi <= Dy::ZERO && !step_est.may_pos_inf() && step_est.not_nan();
        } else {
            self.every_step_non_neg = false;
            self.every_step_non_pos = false;
        }
        if step_est.is_strictly_finite()
            && let Some(se) = step_est.err
        {
            self.step_ideal_lo = self.step_ideal_lo.add_down(se.ideal_lo);
            self.step_ideal_hi = self.step_ideal_hi.add_up(se.ideal_hi);
            self.step_mag_lo = self.step_mag_lo.add_down(se.mag_lo);
            self.step_mag_hi = self.step_mag_hi.add_up(se.mag_hi);
            self.max_step_mag_rel = self.max_step_mag_rel.max(se.mag_rel);
            self.max_step_mag_abs = self.max_step_mag_abs.max(se.mag_abs);
            self.every_step_ideal_non_neg &= se.ideal_lo >= Dy::ZERO;
            self.every_step_ideal_non_pos &= se.ideal_hi <= Dy::ZERO;
            self.every_step_cancellation_free &= se.is_cancellation_free_sign_definite();
        } else {
            self.step_err_known = false;
            self.every_step_ideal_non_neg = false;
            self.every_step_ideal_non_pos = false;
            self.every_step_cancellation_free = false;
        }
        self.steps_per_iter += 1;
    }

    fn finish(
        self,
        fmt: FloatFormat,
        rounding: FoldRounding,
        allow_zero_int_init: bool,
    ) -> AdditiveFoldSpec {
        AdditiveFoldSpec {
            step_abs_sum: self.step_abs_sum,
            max_single_step_abs: self.max_single_step_abs,
            every_step_non_neg: self.every_step_non_neg,
            every_step_non_pos: self.every_step_non_pos,
            delta_unbounded: self.delta_unbounded,
            delta_intrinsic_pos_inf: self.delta_intrinsic_pos_inf,
            delta_intrinsic_neg_inf: self.delta_intrinsic_neg_inf,
            delta_overflow_pos_inf: self.delta_overflow_pos_inf,
            delta_overflow_neg_inf: self.delta_overflow_neg_inf,
            delta_intrinsic_nan: self.delta_intrinsic_nan,
            delta_overflow_nan: self.delta_overflow_nan,
            steps_per_iter: self.steps_per_iter.max(1),
            rounding,
            fmt,
            ftz: self.ftz,
            is_mma: self.is_mma,
            extra_step_rel: self.extra_step_rel,
            extra_step_abs: self.extra_step_abs,
            allow_zero_int_init,
            step_err_known: self.step_err_known,
            step_ideal_lo: self.step_ideal_lo,
            step_ideal_hi: self.step_ideal_hi,
            step_mag_lo: self.step_mag_lo,
            step_mag_hi: self.step_mag_hi,
            max_step_mag_rel: self.max_step_mag_rel,
            max_step_mag_abs: self.max_step_mag_abs,
            every_step_ideal_non_neg: self.every_step_ideal_non_neg,
            every_step_ideal_non_pos: self.every_step_ideal_non_pos,
            every_step_cancellation_free: self.every_step_cancellation_free,
        }
    }
}

fn try_detect_additive_recurrence(
    reg: &str,
    reg_writes: &[(usize, &PtxInst)],
    pre_header: &BlockState,
    pre_inst_states: &BTreeMap<(usize, u32), BlockState>,
    ctx: &TransferCtx<'_>,
) -> Option<LoopRecurrence> {
    let is_mma_like =
        |i: &PtxInst| i.opcode == "mma" || (i.opcode == "wgmma" && i.has_modifier("mma_async"));
    let all_mma = reg_writes.iter().all(|(_, i)| is_mma_like(i));
    if !all_mma && reg_writes.len() != 1 {
        return None;
    }

    let mut builder = AdditiveFoldBuilder::new(all_mma);
    let mut fmt_opt: Option<FloatFormat> = None;
    let mut rounding_opt: Option<FoldRounding> = None;
    let basis = ctx.spec_basis.as_ref();
    let arch = ctx.lowered.launch_contract.target_sm;

    for &(bb, inst) in reg_writes {
        let st = pre_inst_states.get(&(bb, inst.site_id))?;
        let op = inst.opcode.as_str();
        if op == "mma" {
            let desc = MmaDescriptor::parse(inst).ok()?;
            let kind = desc.kind;
            let out_is_f16 = desc.d_dtype == DType::F16;
            let out_fmt = if out_is_f16 {
                FloatFormat::F16
            } else {
                FloatFormat::F32
            };
            if let Some(f) = fmt_opt
                && f != out_fmt
            {
                return None;
            }
            fmt_opt = Some(out_fmt);
            let step_rounding = if out_is_f16 {
                FoldRounding::AllRn
            } else {
                FoldRounding::MmaF32Rz
            };
            if let Some(r) = rounding_opt
                && r != step_rounding
            {
                return None;
            }
            rounding_opt = Some(step_rounding);

            let Operand::Tuple(d_ops) = inst.operands.first()? else {
                return None;
            };
            let Operand::Tuple(c_ops) = inst.operands.get(3)? else {
                return None;
            };
            let pos = d_ops
                .iter()
                .position(|o| matches!(o, Operand::Reg(r) if r == reg))?;
            if !matches!(c_ops.get(pos), Some(Operand::Reg(r)) if r == reg) {
                return None;
            }

            let step_est = eval_mma_dot_unrounded(inst, kind, st)?;
            let (sr, sa) = mma_step_error(arch, kind, out_is_f16);
            let sub_abs = eval_mma_subnormal_abs(inst, arch, kind, out_is_f16, st);
            builder.extra_step_rel = builder.extra_step_rel.max(sr);
            builder.extra_step_abs = builder.extra_step_abs.max(sa.add_up(sub_abs));
            builder.observe_step(&step_est);
            continue;
        }
        if op == "wgmma" && inst.has_modifier("mma_async") {
            let desc = WgmmaDescriptor::parse(inst).ok()?;
            if !matches!(inst.operands.get(3), Some(Operand::ImmInt(1))) {
                return None;
            }
            let Operand::Tuple(d_ops) = inst.operands.first()? else {
                return None;
            };
            if !d_ops
                .iter()
                .any(|o| matches!(o, Operand::Reg(r) if r == reg))
            {
                return None;
            }
            let out_is_f16 = desc.d_dtype == DType::F16;
            let out_fmt = if out_is_f16 {
                FloatFormat::F16
            } else {
                FloatFormat::F32
            };
            if let Some(f) = fmt_opt
                && f != out_fmt
            {
                return None;
            }
            fmt_opt = Some(out_fmt);
            let step_rounding = if out_is_f16 {
                FoldRounding::AllRn
            } else {
                FoldRounding::MmaF32Rz
            };
            if let Some(r) = rounding_opt
                && r != step_rounding
            {
                return None;
            }
            rounding_opt = Some(step_rounding);

            let step_est = eval_wgmma_dot_unrounded(inst, &desc, st, ctx)?;
            let (sr, sa) = wgmma_step_error(desc.kind, out_is_f16);
            let sub_abs = eval_wgmma_subnormal_abs(inst, &desc, out_is_f16, st, ctx);
            builder.extra_step_rel = builder.extra_step_rel.max(sr);
            builder.extra_step_abs = builder.extra_step_abs.max(sa.add_up(sub_abs));
            builder.observe_step(&step_est);
            continue;
        }

        if !is_float_inst(inst) {
            return None;
        }
        let fmt = inst_float_format(inst);
        fmt_opt = Some(fmt);
        let rmode = inst.parse_float_round_mode();
        let step_rounding = match rmode {
            FloatRoundMode::Rz => FoldRounding::ScalarRz,
            FloatRoundMode::Rn => FoldRounding::AllRn,
            m @ (FloatRoundMode::Rp | FloatRoundMode::Rm) => FoldRounding::Directed(m),
        };
        rounding_opt = Some(step_rounding);
        let ftz = inst.has_modifier("ftz");
        if ftz {
            builder.ftz = true;
            builder.extra_step_abs = builder.extra_step_abs.max(fmt.min_pos_normal());
        }

        let step_est = match op {
            "add" => {
                let (a, b) = (inst.operands.get(1)?, inst.operands.get(2)?);
                if matches!(a, Operand::Reg(r) if r == reg)
                    && !matches!(b, Operand::Reg(r) if r == reg)
                {
                    eval_float_operand(b, fmt, st, basis).apply_input_ftz(fmt, ftz)
                } else if matches!(b, Operand::Reg(r) if r == reg)
                    && !matches!(a, Operand::Reg(r) if r == reg)
                {
                    eval_float_operand(a, fmt, st, basis).apply_input_ftz(fmt, ftz)
                } else {
                    return None;
                }
            }
            "fma" | "mad" => {
                let (a, b, c) = (
                    inst.operands.get(1)?,
                    inst.operands.get(2)?,
                    inst.operands.get(3)?,
                );
                if !matches!(c, Operand::Reg(r) if r == reg)
                    || matches!(a, Operand::Reg(r) if r == reg)
                    || matches!(b, Operand::Reg(r) if r == reg)
                {
                    return None;
                }
                let ba = eval_float_operand(a, fmt, st, basis).apply_input_ftz(fmt, ftz);
                let bb = eval_float_operand(b, fmt, st, basis).apply_input_ftz(fmt, ftz);
                eval_real_mul_unrounded(a, b, &ba, &bb)
            }
            _ => return None,
        };

        builder.observe_step(&step_est);
    }

    let fmt = fmt_opt?;
    let rounding = rounding_opt?;
    let allow_zero_int_init = all_mma && fmt == FloatFormat::F16;
    pre_header_float_est(pre_header, reg, fmt, allow_zero_int_init)?;

    Some(LoopRecurrence::AdditiveFold(Box::new(builder.finish(
        fmt,
        rounding,
        allow_zero_int_init,
    ))))
}

struct BodyPassResult {
    block_in: BTreeMap<usize, BlockState>,
    back_edge: Option<BlockState>,
    exit_edge: Option<BlockState>,
    converged: bool,
}

/// Evaluates one pass through `loop_nodes` starting from `header_in` (recursively summarizing any
/// nested inner loops encountered inside `loop_nodes`).
fn eval_loop_body_once(
    header_bb: usize,
    loop_nodes: &BTreeSet<usize>,
    exit_bb: Option<usize>,
    header_in: &BlockState,
    ctx: &TransferCtx<'_>,
) -> BodyPassResult {
    let cfg = &ctx.lowered.cfg;
    let rpo_rank = super::compute_rpo_rank(cfg);
    let mut block_in: BTreeMap<usize, BlockState> = BTreeMap::new();
    block_in.insert(header_bb, header_in.clone());
    let mut back_edge: Option<BlockState> = None;
    let mut exit_edge: Option<BlockState> = None;
    let mut converged = true;

    let mut worklist: BTreeSet<(usize, usize)> = BTreeSet::new();
    worklist.insert((rpo_rank[header_bb], header_bb));
    let mut steps = 0usize;
    let max_steps = loop_nodes.len().saturating_mul(24).saturating_add(64);

    while let Some((_, bb)) = worklist.pop_first() {
        steps += 1;
        if steps > max_steps {
            converged = false;
            break;
        }
        let Some(mut st) = block_in.get(&bb).cloned() else {
            continue;
        };

        // Nested canonical loop inside `loop_nodes`: summarize cleanly and route its exit edge.
        // Non-canonical (`None`) inner loops fall through so the worklist fails closed via budget.
        if bb != header_bb
            && let Some(inner_nodes) = cfg.loops.get(&bb)
            && let Some(shape) = cfg.loop_shapes.get(&bb)
        {
            let exit_target = match shape {
                CanonicalLoopShape::MbarrierSpin {
                    exit_bb: spin_exit, ..
                } => {
                    super::eval_block_and_term_taint(bb, &mut st, ctx);
                    if !ctx.published_tma_smem.regions.is_empty() {
                        st.smem = SmemSummary::join(&st.smem, &ctx.published_tma_smem);
                    }
                    Some((*spin_exit, st))
                }
                CanonicalLoopShape::FlagAcquireSpin {
                    exit_bb: spin_exit, ..
                } => {
                    super::eval_block_and_term_taint(bb, &mut st, ctx);
                    Some((*spin_exit, st))
                }
                CanonicalLoopShape::PreTested {
                    exit_bb: inner_exit,
                }
                | CanonicalLoopShape::BottomTested {
                    exit_bb: inner_exit,
                    ..
                } => {
                    let sub = summarize_natural_loop(bb, inner_nodes, &st, ctx);
                    converged &= sub.converged;
                    for (ibb, ist) in sub.inner_states {
                        block_in
                            .entry(ibb)
                            .and_modify(|prev| *prev = BlockState::join(prev, &ist))
                            .or_insert(ist);
                    }
                    sub.exit_state.map(|ex_st| (*inner_exit, ex_st))
                }
            };
            if let Some((ex_bb, ex_st)) = exit_target {
                if ex_bb == header_bb {
                    back_edge = Some(match back_edge {
                        Some(prev) => BlockState::join(&prev, &ex_st),
                        None => ex_st,
                    });
                } else if Some(ex_bb) == exit_bb {
                    exit_edge = Some(match exit_edge {
                        Some(prev) => BlockState::join(&prev, &ex_st),
                        None => ex_st,
                    });
                } else if loop_nodes.contains(&ex_bb) {
                    push_inner_state(ex_bb, ex_st, &rpo_rank, &mut block_in, &mut worklist);
                }
            }
            continue;
        }

        super::eval_block_and_term_taint(bb, &mut st, ctx);

        for succ in cfg.blocks[bb].successors() {
            if succ == header_bb && cfg.back_edges.contains(&(bb, succ)) {
                back_edge = Some(match back_edge {
                    Some(prev) => BlockState::join(&prev, &st),
                    None => st.clone(),
                });
            } else if Some(succ) == exit_bb {
                exit_edge = Some(match exit_edge {
                    Some(prev) => BlockState::join(&prev, &st),
                    None => st.clone(),
                });
            } else if loop_nodes.contains(&succ) {
                push_inner_state(succ, st.clone(), &rpo_rank, &mut block_in, &mut worklist);
            }
        }
    }

    BodyPassResult {
        block_in,
        back_edge,
        exit_edge,
        converged,
    }
}

fn push_inner_state(
    succ: usize,
    st: BlockState,
    rpo_rank: &[usize],
    block_in: &mut BTreeMap<usize, BlockState>,
    worklist: &mut BTreeSet<(usize, usize)>,
) {
    let changed = match block_in.get(&succ) {
        None => {
            block_in.insert(succ, st);
            true
        }
        Some(prev) => {
            let next = BlockState::join(prev, &st);
            if &next != prev {
                block_in.insert(succ, next);
                true
            } else {
                false
            }
        }
    };
    if changed {
        worklist.insert((rpo_rank[succ], succ));
    }
}

pub(super) fn eval_block_insts(bb: usize, st: &mut BlockState, ctx: &TransferCtx<'_>) {
    for inst in ctx.lowered.cfg.blocks[bb].insts(&ctx.lowered.entry) {
        transfer_inst(inst, st, ctx);
    }
}

fn collect_modified_regs(loop_nodes: &BTreeSet<usize>, ctx: &TransferCtx<'_>) -> BTreeSet<String> {
    let mut regs = BTreeSet::new();
    for &bb in loop_nodes {
        for inst in ctx.lowered.cfg.blocks[bb].insts(&ctx.lowered.entry) {
            if let Some(dst_op) = inst.operands.first() {
                for r in collect_dst_reg_names(dst_op) {
                    regs.insert(r.to_string());
                }
            }
        }
    }
    regs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::{lower_entry_to_core, parse_ptx};
    use crate::spec::{
        BufferAccess, DimBound, LaunchBinding, NumericsMode, NumericsPolicy, OpSpec, ParamSpec,
        PointwiseOp, SpecDType, TensorNode,
    };

    #[test]
    fn collect_modified_regs_tracks_secondary_dual_reg_outputs_in_loops() {
        // Direct AST helper check for DualReg(r, q), discard primary (`_|%p`), and Tuple.
        let dual_both = Operand::DualReg("%p0".into(), "%p1".into());
        let mut defined = Vec::new();
        dual_both.for_each_defined_reg(|r| defined.push(r));
        assert_eq!(defined, vec!["%p0", "%p1"]);

        let dual_discard = Operand::DualReg("_".into(), "%p2".into());
        defined.clear();
        dual_discard.for_each_defined_reg(|r| defined.push(r));
        assert_eq!(defined, vec!["%p2"]);

        // End-to-end loop regression: `setp.lt.s32 %p0|%p1, ...` and `elect.sync _|%p2, -1`
        // inside a counted loop must BOTH surface their secondary registers in `collect_modified_regs`.
        let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64

.visible .entry dual_reg_loop(
    .param .u64 out_ptr
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<4>;
    .reg .u64 %rd<2>;

    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, 0;
    mov.u32 %r1, 4;
L_HEAD:
    setp.lt.s32 %p0|%p1, %r0, %r1;
    @!%p0 bra L_EXIT;
    elect.sync _|%p2, 0xffffffff;
    add.s32 %r0, %r0, 1;
    bra L_HEAD;
L_EXIT:
    mov.u32 %r2, %tid.x;
    setp.lt.u32 %p3, %r2, 1;
    @!%p3 bra L_DONE;
    st.global.f32 [%rd0], 0f3f800000;
L_DONE:
    ret;
}
"#;
        let spec = OpSpec {
            op_name: "dual_reg_loop".into(),
            dims: BTreeMap::from([(
                "n".into(),
                DimBound {
                    min: Some(1),
                    max: Some(1),
                    eq: Some(1),
                    multiple_of: None,
                },
            )]),
            params: vec![ParamSpec::Buffer {
                name: "out_ptr".into(),
                dtype: SpecDType::F32,
                shape: vec!["n".into()],
                access: BufferAccess::InOut,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            }],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: None,
            },
            math: vec![TensorNode::Pointwise {
                out: "out_ptr".into(),
                func: PointwiseOp::Scale,
                inputs: vec!["out_ptr".into()],
                const_f64: Some(1.0),
            }],
        };
        let launch = LaunchBinding {
            entry: "dual_reg_loop".into(),
            target_sm: "sm_120a".into(),
            cuda_minor_version: 0,
            grid: ["1".into(), "1".into(), "1".into()],
            block: [32, 1, 1],
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 49_152,
            pdl: false,
            pdl_dependent: vec![],
            arg_map: vec![],
            tensor_maps: BTreeMap::new(),
            multi_gpu: None,
        };

        let module = parse_ptx(ptx).expect("parse dual_reg_loop PTX");
        let lowered = lower_entry_to_core(&module, &spec, &launch).expect("lower dual_reg_loop");
        let verified_smem = BTreeSet::new();
        let ctx = TransferCtx::new(&lowered, &spec, &launch, &verified_smem, None);
        let loop_nodes = lowered
            .cfg
            .loops
            .values()
            .next()
            .expect("expected one natural loop");
        let modified = collect_modified_regs(loop_nodes, &ctx);
        assert!(
            modified.contains("%p0") && modified.contains("%p1"),
            "setp DualReg secondary predicate `%p1` must be tracked: {modified:?}"
        );
        assert!(
            modified.contains("%p2"),
            "elect.sync DualReg secondary predicate `%p2` must be tracked: {modified:?}"
        );
        assert!(
            !modified.contains("_"),
            "discard operand `_` must never enter modified regs: {modified:?}"
        );
    }
}
