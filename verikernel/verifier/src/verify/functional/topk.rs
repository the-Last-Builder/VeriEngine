//! Sound lifting and weak-order equivalence proofs for ranked `TopK` (`k >= 1`) bounded
//! insertion/sorting recurrences in both register-resident (`1 <= k <= 8`) and shared-memory
//! (`k >= 1`, including symbolic `k` and `k = 512`) PTX loops.

use super::expr::{
    BinaryMathOp, ExprReduceKind, IdxAtom, IdxExpr, IdxGuard, TensorExpr, TopKOutputKind,
    TopKTieBreak, UnaryMathOp, has_opaque, idx_guard_implies_other, subst_var,
};
use crate::ptx::VarTable;
use crate::spec::{NumericsMode, OpSpec, ParamSpec};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::CmpOp;

/// Prefix for symbolic pre-iteration value placeholders used during loop-body probing.
pub(super) const TOPK_PRE_VAL_PREFIX: &str = "__vk_topk_pre_val::";
/// Prefix for symbolic pre-iteration index placeholders used during loop-body probing.
pub(super) const TOPK_PRE_IDX_PREFIX: &str = "__vk_topk_pre_idx::";
/// Prefix for symbolic shared-memory slot value placeholders `s_best[j]`.
pub(super) const TOPK_SMEM_VAL_PREFIX: &str = "__vk_topk_smem_val::";
/// Prefix for symbolic shared-memory slot index placeholders `s_out[j]`.
pub(super) const TOPK_SMEM_IDX_PREFIX: &str = "__vk_topk_smem_idx::";

const MAX_FLOAT_COND_NODES: usize = 256;
const MAX_REGISTER_TOPK_K: usize = 8;

/// Pure decision tree over floating-point order comparisons tracked inside `lift.rs`.
///
/// Only consumed by verified `TopK` recurrence lifting; never bypasses `Opaque` on arbitrary code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum FloatCondVal {
    Expr(TensorExpr),
    Idx(IdxExpr),
    Select {
        op: CmpOp,
        lhs: Box<FloatCondVal>,
        rhs: Box<FloatCondVal>,
        then_val: Box<FloatCondVal>,
        else_val: Box<FloatCondVal>,
    },
}

impl FloatCondVal {
    fn node_count(&self) -> usize {
        match self {
            Self::Expr(_) | Self::Idx(_) => 1,
            Self::Select {
                lhs,
                rhs,
                then_val,
                else_val,
                ..
            } => {
                1 + lhs.node_count()
                    + rhs.node_count()
                    + then_val.node_count()
                    + else_val.node_count()
            }
        }
    }

    pub(super) fn try_select(
        op: CmpOp,
        lhs: Self,
        rhs: Self,
        then_val: Self,
        else_val: Self,
    ) -> Option<Self> {
        let node = Self::Select {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            then_val: Box::new(then_val),
            else_val: Box::new(else_val),
        };
        (node.node_count() <= MAX_FLOAT_COND_NODES).then_some(node)
    }

    fn collect_expr_leaves(&self, out: &mut BTreeSet<TensorExpr>) {
        match self {
            Self::Expr(e) => {
                out.insert(e.clone());
            }
            Self::Idx(_) => {}
            Self::Select {
                lhs,
                rhs,
                then_val,
                else_val,
                ..
            } => {
                lhs.collect_expr_leaves(out);
                rhs.collect_expr_leaves(out);
                then_val.collect_expr_leaves(out);
                else_val.collect_expr_leaves(out);
            }
        }
    }

    fn collect_idx_leaves(&self, out: &mut BTreeSet<IdxExpr>) {
        match self {
            Self::Expr(_) => {}
            Self::Idx(i) => {
                out.insert(i.clone());
            }
            Self::Select {
                lhs,
                rhs,
                then_val,
                else_val,
                ..
            } => {
                lhs.collect_idx_leaves(out);
                rhs.collect_idx_leaves(out);
                then_val.collect_idx_leaves(out);
                else_val.collect_idx_leaves(out);
            }
        }
    }
}

/// Verified register-based ranked `TopK` loop lifting result.
#[derive(Clone, Debug)]
pub(super) struct RegisterTopKResult {
    pub largest: bool,
    pub tie_break: TopKTieBreak,
    pub lo: IdxExpr,
    pub hi: IdxExpr,
    pub body: TensorExpr,
    pub val_regs: Vec<String>,
    pub idx_regs: Vec<Option<String>>,
}

/// One guarded shared-memory store recorded during single-iteration inner-loop probing.
#[derive(Clone, Debug)]
pub(super) struct SmemProbeStore {
    pub region_id: u32,
    pub offset: IdxExpr,
    pub width_bytes: u32,
    pub val_expr: TensorExpr,
    pub val_idx: Option<IdxExpr>,
    /// Active floating-point predicates (predicate + polarity `true => holds`).
    pub float_guards: Vec<(CmpOp, TensorExpr, TensorExpr)>,
    /// Active integer branch guards, including the inner loop bound.
    pub int_guards: Vec<IdxGuard>,
}

/// Verified initialization of a shared-memory array before a bounded `TopK` outer loop.
#[derive(Clone, Debug)]
pub(super) enum SmemTopKInit {
    /// Initialized to `-inf` (`largest = true`) or `+inf` (`largest = false`) across `0..cap`.
    SentinelInf {
        neg_inf: bool,
        stride_bytes: i64,
        base_bytes: i64,
        init_lo: IdxExpr,
        init_hi: IdxExpr,
    },
    /// Already holds ranked `TopKArray` over `[lo, hi)` of capacity `cap`.
    PriorTopK {
        output: TopKOutputKind,
        largest: bool,
        tie_break: TopKTieBreak,
        bound_id: u32,
        lo: IdxExpr,
        hi: IdxExpr,
        cap: IdxExpr,
        body: TensorExpr,
        stride_bytes: i64,
        base_bytes: i64,
    },
}

/// Verified shared-memory bounded insertion-sort `TopK` lifting result.
#[derive(Clone, Debug)]
pub(super) struct SmemTopKResult {
    pub best_region: u32,
    pub best_base: i64,
    pub best_stride: i64,
    pub out_region: Option<(u32, i64, i64)>,
    pub largest: bool,
    pub tie_break: TopKTieBreak,
    pub lo: IdxExpr,
    pub hi: IdxExpr,
    pub cap: IdxExpr,
    pub body: TensorExpr,
}

fn eval_cmp_i64(op: CmpOp, a: i64, b: i64) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

/// Evaluates a `FloatCondVal` to a concrete value leaf under a valuation mapping every allowed
/// score `TensorExpr` to a concrete integer rank. Returns `None` if an unmodeled leaf appears.
fn eval_fc_as_val<'a>(
    fc: &'a FloatCondVal,
    vals: &BTreeMap<TensorExpr, i64>,
) -> Option<&'a TensorExpr> {
    match fc {
        FloatCondVal::Expr(e) => vals.contains_key(e).then_some(e),
        FloatCondVal::Idx(_) => None,
        FloatCondVal::Select {
            op,
            lhs,
            rhs,
            then_val,
            else_val,
        } => {
            let lv = eval_fc_rank(lhs, vals)?;
            let rv = eval_fc_rank(rhs, vals)?;
            if eval_cmp_i64(*op, lv, rv) {
                eval_fc_as_val(then_val, vals)
            } else {
                eval_fc_as_val(else_val, vals)
            }
        }
    }
}

fn eval_fc_rank(fc: &FloatCondVal, vals: &BTreeMap<TensorExpr, i64>) -> Option<i64> {
    let leaf = eval_fc_as_val(fc, vals)?;
    vals.get(leaf).copied()
}

/// Evaluates a `FloatCondVal` to a concrete index leaf (`IdxExpr`) under a score valuation.
fn eval_fc_as_idx<'a>(
    fc: &'a FloatCondVal,
    vals: &BTreeMap<TensorExpr, i64>,
    allowed_idxs: &BTreeSet<IdxExpr>,
) -> Option<&'a IdxExpr> {
    match fc {
        FloatCondVal::Idx(i) => allowed_idxs.contains(i).then_some(i),
        FloatCondVal::Expr(_) => None,
        FloatCondVal::Select {
            op,
            lhs,
            rhs,
            then_val,
            else_val,
        } => {
            let lv = eval_fc_rank(lhs, vals)?;
            let rv = eval_fc_rank(rhs, vals)?;
            if eval_cmp_i64(*op, lv, rv) {
                eval_fc_as_idx(then_val, vals, allowed_idxs)
            } else {
                eval_fc_as_idx(else_val, vals, allowed_idxs)
            }
        }
    }
}

fn pre_val_expr(reg: &str) -> TensorExpr {
    TensorExpr::ScalarParam(format!("{TOPK_PRE_VAL_PREFIX}{reg}"))
}

fn pre_idx_expr(reg: &str) -> IdxExpr {
    IdxExpr::load_int(format!("{TOPK_PRE_IDX_PREFIX}{reg}"), Vec::new())
}

fn strip_pre_val_reg(expr: &TensorExpr) -> Option<&str> {
    match expr {
        TensorExpr::ScalarParam(name) => name.strip_prefix(TOPK_PRE_VAL_PREFIX),
        _ => None,
    }
}

fn strip_pre_idx_reg(idx: &IdxExpr) -> Option<&str> {
    if idx.constant != 0 || idx.terms.len() != 1 {
        return None;
    }
    let (IdxAtom::LoadInt { buf, coords }, 1) = idx.terms.iter().next()? else {
        return None;
    };
    if !coords.is_empty() {
        return None;
    }
    buf.strip_prefix(TOPK_PRE_IDX_PREFIX)
}

/// Returns true iff `lhs >= rhs` is statically provable from `VarTable`, `known_cmps`, and `OpSpec.dims`.
pub(super) fn provably_idx_ge(
    lhs: &IdxExpr,
    rhs: &IdxExpr,
    known_cmps: &[IdxGuard],
    vars: &VarTable,
    spec: &OpSpec,
) -> bool {
    let diff = lhs.normalize_atomic(vars).sub(&rhs.normalize_atomic(vars));
    if let Some(c) = diff.as_const() {
        return c >= 0;
    }
    if let Some((lo, _)) = diff.static_bounds(vars)
        && lo >= 0
    {
        return true;
    }
    let goal = IdxGuard::new(
        lhs.normalize_atomic(vars),
        CmpOp::Ge,
        rhs.normalize_atomic(vars),
    );
    if known_cmps
        .iter()
        .any(|kc| idx_guard_implies_other(kc, &goal) == Some(true))
    {
        return true;
    }
    // Check direct symbolic dimension lower bounds (`lhs = Var(d)` with `spec.dims[name].min`).
    if let Some((v, 1, c0)) = lhs.normalize_atomic(vars).single_var_affine()
        && let Some(rc) = rhs.normalize_atomic(vars).as_const()
        && let Some(vi) = vars.get(v)
    {
        if let Some(mn) = vi.min_val
            && mn.saturating_add(c0) >= rc
        {
            return true;
        }
        if let Some(db) = spec.dims.get(&vi.name)
            && let Some(mn) = db.eq.or(db.min)
            && (mn as i64).saturating_add(c0) >= rc
        {
            return true;
        }
    }
    false
}

/// Returns `Some(true)` for `-inf`, `Some(false)` for `+inf`, `None` otherwise.
fn is_inf_const(expr: &TensorExpr) -> Option<bool> {
    let TensorExpr::Const(sc) = expr else {
        return None;
    };
    let f = f32::from_bits(sc.f32_bits);
    if f == f32::NEG_INFINITY {
        Some(true)
    } else if f == f32::INFINITY {
        Some(false)
    } else {
        None
    }
}

/// Saturation is an identity for a ranked softmax value: the denominator
/// contains the numerator at precisely the same coordinate, and all summands
/// are nonnegative. Do not generalize this to arbitrary normalized scores.
pub(super) fn is_ranked_probability(expr: &TensorExpr) -> bool {
    let TensorExpr::TopK {
        output: TopKOutputKind::Value,
        bound_id,
        lo,
        hi,
        body,
        ..
    } = expr
    else {
        return false;
    };
    let TensorExpr::Binary {
        op: BinaryMathOp::Div,
        lhs,
        rhs,
    } = body.as_ref()
    else {
        return false;
    };
    let TensorExpr::Reduce {
        kind: ExprReduceKind::Sum,
        bound_id: sum_id,
        lo: l,
        hi: h,
        step: 1,
        body: term,
    } = rhs.as_ref()
    else {
        return false;
    };
    l == lo
        && h == hi
        && matches!(
            term.as_ref(),
            TensorExpr::Unary {
                op: UnaryMathOp::Exp | UnaryMathOp::Exp2,
                ..
            }
        )
        && !super::expr::mentions_bound(term, *bound_id)
        && super::expr::subst_bound(term, *sum_id, &IdxExpr::bound(*bound_id)) == **lhs
}

/// The empty slots must lose even a tie with the worst admissible finite input.
fn sentinel_dominates(init: &TensorExpr, score: &TensorExpr, largest: bool, spec: &OpSpec) -> bool {
    if let Some(negative) = is_inf_const(init) {
        return negative == largest;
    }
    let TensorExpr::Const(c) = init else {
        return false;
    };
    let x = f64::from(f32::from_bits(c.f32_bits));
    let exponential = |e: &TensorExpr| {
        matches!(
            e,
            TensorExpr::Unary {
                op: UnaryMathOp::Exp | UnaryMathOp::Exp2,
                ..
            }
        )
    };
    if largest
        && x < 0.0
        && let TensorExpr::Binary {
            op: BinaryMathOp::Div,
            lhs,
            rhs,
        } = score
        && exponential(lhs)
        && let TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            body,
            ..
        } = rhs.as_ref()
        && exponential(body)
    {
        // A finite exponential divided by a nonzero sum of exponentials is nonnegative.
        return true;
    }
    let TensorExpr::Load { buf, .. } = score else {
        return false;
    };
    spec.params.iter().any(|param| match param {
        ParamSpec::Buffer {
            name,
            dtype,
            value_range,
            ..
        } if name == buf => {
            if largest {
                value_range
                    .map(|r| r.min)
                    .or_else(|| dtype.min_finite_f64())
                    .is_some_and(|lo| x < lo)
            } else {
                value_range
                    .map(|r| r.max)
                    .or_else(|| dtype.max_finite_f64())
                    .is_some_and(|hi| x > hi)
            }
        }
        _ => false,
    })
}

/// Exhaustively verifies that inserting `(score, iv)` into sorted `[(V_0, I_0), ..., (V_{k-1}, I_{k-1})]`
/// matches `(largest, tie_break)` across all `2^(k-1)` tie-equivalence classes of `V_0..V_{k-1}`
/// and all `2*levels + 1` relative order positions of `score`.
fn verify_register_insertion_transition(
    val_regs: &[String],
    idx_regs: &[Option<String>],
    post_fcs: &BTreeMap<String, FloatCondVal>,
    score_expr: &TensorExpr,
    iv_idx: &IdxExpr,
    largest: bool,
    tie_break: TopKTieBreak,
) -> bool {
    let k = val_regs.len();
    if !(1..=MAX_REGISTER_TOPK_K).contains(&k) {
        return false;
    }
    let v_syms: Vec<TensorExpr> = val_regs.iter().map(|r| pre_val_expr(r)).collect();
    let i_syms: Vec<Option<IdxExpr>> = idx_regs
        .iter()
        .map(|opt| opt.as_ref().map(|r| pre_idx_expr(r)))
        .collect();
    let mut allowed_idxs = BTreeSet::new();
    allowed_idxs.insert(iv_idx.clone());
    for sym in i_syms.iter().flatten() {
        allowed_idxs.insert(sym.clone());
    }

    // Enumerate all `2^(k-1)` tie masks among `V_0 >= V_1 >= ... >= V_{k-1}` (or `<=` for `!largest`).
    let mask_count = 1usize << (k - 1);
    for tie_mask in 0..mask_count {
        // Assign concrete levels spaced by 2 so intermediate values exist between distinct levels.
        let mut levels = vec![0i64; k];
        let mut cur = 0i64;
        for j in (0..k).rev() {
            levels[j] = cur;
            if j > 0 && ((tie_mask >> (j - 1)) & 1) == 0 {
                cur += 2;
            }
        }
        // For `!largest`, reverse signs so `V_0 <= V_1 <= ... <= V_{k-1}`.
        if !largest {
            for lv in &mut levels {
                *lv = -*lv;
            }
        }
        let min_lv = levels.iter().copied().min().unwrap_or(0);
        let max_lv = levels.iter().copied().max().unwrap_or(0);

        // Candidate `score` values cover every distinct level and every strict gap `(min-1 ..= max+1)`.
        for s_val in (min_lv - 1)..=(max_lv + 1) {
            let mut valuation = BTreeMap::new();
            for j in 0..k {
                valuation.insert(v_syms[j].clone(), levels[j]);
            }
            valuation.insert(score_expr.clone(), s_val);

            // Compute exact insertion index `ins_pos` in `0..=k`.
            let ins_pos = (0..k)
                .find(|&j| match (largest, tie_break) {
                    (true, TopKTieBreak::LowerIndex) => s_val > levels[j],
                    (true, TopKTieBreak::HigherIndex) => s_val >= levels[j],
                    (false, TopKTieBreak::LowerIndex) => s_val < levels[j],
                    (false, TopKTieBreak::HigherIndex) => s_val <= levels[j],
                })
                .unwrap_or(k);

            for j in 0..k {
                let expected_v: &TensorExpr = if j < ins_pos {
                    &v_syms[j]
                } else if j == ins_pos {
                    score_expr
                } else {
                    &v_syms[j - 1]
                };
                let Some(v_fc) = post_fcs.get(&val_regs[j]) else {
                    return false;
                };
                let Some(actual_v) = eval_fc_as_val(v_fc, &valuation) else {
                    return false;
                };
                // For values, if `actual_v` has equal concrete rank to `expected_v` (e.g. `max` on ties),
                // the value itself is identical; still check concrete rank equality for `Value`.
                let Some(&act_rank) = valuation.get(actual_v) else {
                    return false;
                };
                let Some(&exp_rank) = valuation.get(expected_v) else {
                    return false;
                };
                if act_rank != exp_rank {
                    return false;
                }

                if let Some(ref ireg) = idx_regs[j] {
                    let expected_i: &IdxExpr = if j < ins_pos {
                        let Some(sym) = i_syms[j].as_ref() else {
                            return false;
                        };
                        sym
                    } else if j == ins_pos {
                        iv_idx
                    } else {
                        let Some(sym) = i_syms[j - 1].as_ref() else {
                            return false;
                        };
                        sym
                    };
                    let Some(i_fc) = post_fcs.get(ireg) else {
                        return false;
                    };
                    let Some(actual_i) = eval_fc_as_idx(i_fc, &valuation, &allowed_idxs) else {
                        return false;
                    };
                    // Indices MUST match exact identity (strict tie-breaking!).
                    if actual_i != expected_i {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Exhaustively verifies that `k` pre-loop registers `(val_regs, idx_regs)` hold the exact sorted
/// `TopK` of `[score(0), ..., score(k-1)]` under `(largest, tie_break)`.
fn verify_prefix_sorted_init(
    val_regs: &[String],
    idx_regs: &[Option<String>],
    pre_fcs: &BTreeMap<String, FloatCondVal>,
    score_expr: &TensorExpr,
    iv_var: u32,
    largest: bool,
    tie_break: TopKTieBreak,
) -> bool {
    let k = val_regs.len();
    // Bounded exhaustive weak-order check over `k` elements (`k^k` valuations: `k=2 -> 4`, `k=3 -> 27`, `k=4 -> 256`).
    if !(1..=4).contains(&k) {
        return false;
    }
    let elem_vals: Vec<TensorExpr> = (0..k)
        .map(|i| subst_var(score_expr, iv_var, &IdxExpr::constant(i as i64)))
        .collect();
    let elem_idxs: Vec<IdxExpr> = (0..k).map(|i| IdxExpr::constant(i as i64)).collect();
    let allowed_idxs: BTreeSet<IdxExpr> = elem_idxs.iter().cloned().collect();

    // Ensure all `k` element expressions are distinct symbolic leaves (otherwise valuation keys collide).
    let uniq_elems: BTreeSet<&TensorExpr> = elem_vals.iter().collect();
    if uniq_elems.len() != k {
        return false;
    }

    let total_assignments = k.pow(k as u32);
    for code in 0..total_assignments {
        let mut assignment = vec![0i64; k];
        let mut tmp = code;
        for a in &mut assignment {
            *a = (tmp % k) as i64;
            tmp /= k;
        }
        let mut valuation = BTreeMap::new();
        for i in 0..k {
            valuation.insert(elem_vals[i].clone(), assignment[i]);
        }

        // Compute exact reference sorted order on `(idx, val)`.
        let mut order: Vec<(usize, i64)> = assignment.iter().copied().enumerate().collect();
        order.sort_by(|&(ia, va), &(ib, vb)| {
            let v_ord = if largest { vb.cmp(&va) } else { va.cmp(&vb) };
            v_ord.then_with(|| match tie_break {
                TopKTieBreak::LowerIndex => ia.cmp(&ib),
                TopKTieBreak::HigherIndex => ib.cmp(&ia),
            })
        });

        for j in 0..k {
            let (exp_idx, exp_val) = order[j];
            let Some(v_fc) = pre_fcs.get(&val_regs[j]) else {
                return false;
            };
            let Some(act_v) = eval_fc_as_val(v_fc, &valuation) else {
                return false;
            };
            if valuation.get(act_v).copied() != Some(exp_val) {
                return false;
            }
            if let Some(ref ireg) = idx_regs[j] {
                let Some(i_fc) = pre_fcs.get(ireg) else {
                    return false;
                };
                let Some(act_i) = eval_fc_as_idx(i_fc, &valuation, &allowed_idxs) else {
                    return false;
                };
                if *act_i != elem_idxs[exp_idx] {
                    return false;
                }
            }
        }
    }
    true
}

/// Attempts to recognize and prove a register-based ranked `TopK` insertion recurrence (`1 <= k <= 8`)
/// inside a counted loop. Only ArgMax permits a strided partition.
#[allow(clippy::too_many_arguments)]
pub(super) fn analyze_register_topk_loop(
    pre_exprs: &BTreeMap<String, TensorExpr>,
    pre_fcs: &BTreeMap<String, FloatCondVal>,
    probe_post_fcs: &BTreeMap<String, FloatCondVal>,
    iv_var: u32,
    lo: &IdxExpr,
    hi: &IdxExpr,
    step: i64,
    known_cmps: &[IdxGuard],
    vars: &VarTable,
    spec: &OpSpec,
) -> Option<RegisterTopKResult> {
    if !spec.numerics.require_finite || spec.numerics.mode != NumericsMode::ExactAlgebraic {
        return None;
    }
    let iv_idx = if step == 1 {
        IdxExpr::var(iv_var)
    } else {
        let tid = vars.id_of("tid.x")?;
        if vars.var_bounds(tid)? != (0, step - 1)
            || step < 32
            || step % 32 != 0
            || !lo.is_zero()
            || hi.normalize_atomic(vars).as_const()? % step != 0
        {
            return None;
        }
        IdxExpr::var(iv_var).add(&IdxExpr::var(tid))
    };

    // 1. Identify candidate value registers (post-state is a `FloatCondVal::Select` referencing
    //    `__vk_topk_pre_val::<r>` and one common candidate `score_expr`).
    let mut score_candidates: BTreeMap<TensorExpr, Vec<String>> = BTreeMap::new();
    for (reg, fc) in probe_post_fcs {
        if !matches!(fc, FloatCondVal::Select { .. }) {
            continue;
        }
        let mut expr_leaves = BTreeSet::new();
        fc.collect_expr_leaves(&mut expr_leaves);
        let mut idx_leaves = BTreeSet::new();
        fc.collect_idx_leaves(&mut idx_leaves);
        if !idx_leaves.is_empty() {
            continue;
        }
        let mut pre_val_refs = Vec::new();
        let mut non_pre = Vec::new();
        for leaf in expr_leaves {
            if let Some(r) = strip_pre_val_reg(&leaf) {
                pre_val_refs.push(r.to_string());
            } else if has_opaque(&leaf).is_none() {
                non_pre.push(leaf);
            } else {
                non_pre.clear();
                pre_val_refs.clear();
                break;
            }
        }
        if non_pre.len() == 1 && pre_val_refs.iter().any(|r| r == reg) {
            score_candidates
                .entry(non_pre.remove(0))
                .or_default()
                .push(reg.clone());
        }
    }

    for (score_expr, mut cand_vregs) in score_candidates {
        if cand_vregs.len() > MAX_REGISTER_TOPK_K {
            continue;
        }
        // Order value registers by how many pre-value registers their transition depends on:
        // slot `0` depends only on `{V_0, S}` (count 1), slot `j` depends on `{V_0..V_j, S}` (count j+1).
        let mut dep_counts: Vec<(usize, BTreeSet<String>, String)> = Vec::new();
        for r in cand_vregs.drain(..) {
            let mut leaves = BTreeSet::new();
            probe_post_fcs[&r].collect_expr_leaves(&mut leaves);
            let deps: BTreeSet<String> = leaves
                .iter()
                .filter_map(|e| strip_pre_val_reg(e).map(str::to_string))
                .collect();
            dep_counts.push((deps.len(), deps, r));
        }
        dep_counts.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));

        // Verify strict nesting chain `{V_0} ⊂ {V_0, V_1} ⊂ ... ⊂ {V_0..V_{k-1}}` (or allow
        // subset dependencies like `V_j` referencing `{V_{j-1}, V_j}` in branch/selp chains).
        let k = dep_counts.len();
        if step != 1 && k != 1 {
            continue;
        }
        let val_regs: Vec<String> = if dep_counts
            .iter()
            .enumerate()
            .all(|(j, (cnt, _, _))| *cnt == j + 1)
        {
            dep_counts.into_iter().map(|(_, _, r)| r).collect()
        } else {
            // Reconstruct slot chain by chasing `V_0` (depends only on self) -> `V_1` (mentions `V_0` and self) -> ...
            let Some(slot0_pos) = dep_counts
                .iter()
                .position(|(_, deps, r)| deps.len() == 1 && deps.contains(r))
            else {
                continue;
            };
            let mut chain = vec![dep_counts[slot0_pos].2.clone()];
            let mut used = vec![false; k];
            used[slot0_pos] = true;
            while chain.len() < k {
                let prev = chain.last()?.clone();
                let next_pos = dep_counts
                    .iter()
                    .enumerate()
                    .find_map(|(i, (_, deps, r))| {
                        (!used[i] && deps.contains(&prev) && deps.contains(r)).then_some(i)
                    })?;
                used[next_pos] = true;
                chain.push(dep_counts[next_pos].2.clone());
            }
            chain
        };

        // 2. Discover paired index registers (if any) whose post-state selects among `pre_idx` + `iv_idx`.
        let mut cand_iregs: Vec<(BTreeSet<String>, String)> = Vec::new();
        for (reg, fc) in probe_post_fcs {
            if !matches!(fc, FloatCondVal::Select { .. }) {
                continue;
            }
            let mut idx_leaves = BTreeSet::new();
            fc.collect_idx_leaves(&mut idx_leaves);
            if idx_leaves.is_empty() {
                continue;
            }
            let mut has_iv = false;
            let mut pre_idx_refs = BTreeSet::new();
            let mut ok = true;
            for leaf in idx_leaves {
                if leaf == iv_idx {
                    has_iv = true;
                } else if let Some(r) = strip_pre_idx_reg(&leaf) {
                    pre_idx_refs.insert(r.to_string());
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && has_iv && pre_idx_refs.contains(reg) {
                cand_iregs.push((pre_idx_refs, reg.clone()));
            }
        }

        let mut idx_regs: Vec<Option<String>> = vec![None; k];
        if cand_iregs.len() == k
            && let Some(i0_pos) = cand_iregs
                .iter()
                .position(|(deps, r)| deps.len() == 1 && deps.contains(r))
        {
            let mut ichain = vec![cand_iregs[i0_pos].1.clone()];
            let mut used = vec![false; k];
            used[i0_pos] = true;
            let mut complete = true;
            while ichain.len() < k {
                let prev = ichain.last()?.clone();
                if let Some(npos) = cand_iregs.iter().enumerate().find_map(|(i, (deps, r))| {
                    (!used[i] && deps.contains(&prev) && deps.contains(r)).then_some(i)
                }) {
                    used[npos] = true;
                    ichain.push(cand_iregs[npos].1.clone());
                } else {
                    complete = false;
                    break;
                }
            }
            if complete {
                idx_regs = ichain.into_iter().map(Some).collect();
            }
        }

        // 3. Exhaustively verify the transition against all 4 `(largest, tie_break)` semantics.
        let modes = [
            (true, TopKTieBreak::LowerIndex),
            (true, TopKTieBreak::HigherIndex),
            (false, TopKTieBreak::LowerIndex),
            (false, TopKTieBreak::HigherIndex),
        ];
        let mut matched_mode = None;
        for (largest, tie_break) in modes {
            if verify_register_insertion_transition(
                &val_regs,
                &idx_regs,
                probe_post_fcs,
                &score_expr,
                &iv_idx,
                largest,
                tie_break,
            ) {
                matched_mode = Some((largest, tie_break));
                break;
            }
        }
        let Some((largest, tie_break)) = matched_mode else {
            continue;
        };

        // 4. Verify sound initialization & trip range `[out_lo, hi)`.
        let lo_norm = lo.normalize_atomic(vars);
        let hi_norm = hi.normalize_atomic(vars);
        let k_idx = IdxExpr::constant(k as i64);

        // Init-1: Sentinel `-inf` (`largest`) or `+inf` (`!largest`) with `lo == 0` and provable `hi >= k`.
        let sentinel_init_ok = lo_norm.is_zero()
            && provably_idx_ge(&hi_norm, &k_idx, known_cmps, vars, spec)
            && val_regs.iter().all(|r| {
                pre_exprs
                    .get(r)
                    .is_some_and(|init| sentinel_dominates(init, &score_expr, largest, spec))
            });
        if sentinel_init_ok {
            return Some(RegisterTopKResult {
                largest,
                tie_break,
                lo: IdxExpr::zero(),
                hi: hi.clone(),
                body: score_expr,
                val_regs,
                idx_regs,
            });
        }

        // Init-2: Exact sorted finite prefix `[0..k)` with `lo == k` and provable `hi >= k`.
        if lo_norm == k_idx
            && provably_idx_ge(&hi_norm, &k_idx, known_cmps, vars, spec)
            && verify_prefix_sorted_init(
                &val_regs,
                &idx_regs,
                pre_fcs,
                &score_expr,
                iv_var,
                largest,
                tie_break,
            )
        {
            return Some(RegisterTopKResult {
                largest,
                tie_break,
                lo: IdxExpr::zero(),
                hi: hi.clone(),
                body: score_expr,
                val_regs,
                idx_regs,
            });
        }
    }

    None
}

/// Checks whether a float guard `(op, lhs, rhs)` compares `score` against `prev_val` and extracts
/// `(score_expr, largest, tie_break)`.
fn parse_smem_topk_cmp(
    op: CmpOp,
    lhs: &TensorExpr,
    rhs: &TensorExpr,
    prev_val_sym: &TensorExpr,
) -> Option<(TensorExpr, bool, TopKTieBreak)> {
    if rhs == prev_val_sym && lhs != prev_val_sym && has_opaque(lhs).is_none() {
        let (largest, tie_break) = match op {
            CmpOp::Gt => (true, TopKTieBreak::LowerIndex),
            CmpOp::Ge => (true, TopKTieBreak::HigherIndex),
            CmpOp::Lt => (false, TopKTieBreak::LowerIndex),
            CmpOp::Le => (false, TopKTieBreak::HigherIndex),
            _ => return None,
        };
        return Some((lhs.clone(), largest, tie_break));
    }
    if lhs == prev_val_sym && rhs != prev_val_sym && has_opaque(rhs).is_none() {
        let (largest, tie_break) = match op {
            CmpOp::Lt => (true, TopKTieBreak::LowerIndex),
            CmpOp::Le => (true, TopKTieBreak::HigherIndex),
            CmpOp::Gt => (false, TopKTieBreak::LowerIndex),
            CmpOp::Ge => (false, TopKTieBreak::HigherIndex),
            _ => return None,
        };
        return Some((rhs.clone(), largest, tie_break));
    }
    None
}

/// In a nonnegative counted loop `t != 0`, `t >= 1` and `t > 0`
/// all select exactly the slots with space to shift to `j + 1`.
fn exact_shift_guard(g: &IdxGuard, t: u32, vars: &VarTable) -> bool {
    g.lhs.normalize_atomic(vars) == IdxExpr::var(t).normalize_atomic(vars)
        && matches!(
            (g.op, g.rhs.as_const()),
            (CmpOp::Gt | CmpOp::Ne, Some(0)) | (CmpOp::Ge, Some(1))
        )
}

/// Attempts to recognize and prove a shared-memory bounded descending shift-insertion `TopK` loop
/// (`for b = outer_lo..outer_hi { for t = 0..cap { j = cap - 1 - t; ... } }`).
#[allow(clippy::too_many_arguments)]
pub(super) fn analyze_smem_topk_loop(
    outer_iv: u32,
    outer_lo: &IdxExpr,
    outer_hi: &IdxExpr,
    outer_step: i64,
    inner_iv: u32,
    inner_lo: &IdxExpr,
    cap: &IdxExpr,
    inner_step: i64,
    best_region: u32,
    best_init: &SmemTopKInit,
    out_region_info: Option<(u32, i64, i64, Option<&SmemTopKInit>)>,
    stores: &[SmemProbeStore],
    known_cmps: &[IdxGuard],
    vars: &VarTable,
    spec: &OpSpec,
) -> Option<SmemTopKResult> {
    if outer_step != 1 || inner_step != 1 || !inner_lo.normalize_atomic(vars).is_zero() {
        return None;
    }
    let cap_norm = cap.normalize_atomic(vars);
    if !provably_idx_ge(&cap_norm, &IdxExpr::constant(1), known_cmps, vars, spec) {
        return None;
    }

    let (best_stride, best_base) = match best_init {
        SmemTopKInit::SentinelInf {
            stride_bytes,
            base_bytes,
            ..
        }
        | SmemTopKInit::PriorTopK {
            stride_bytes,
            base_bytes,
            ..
        } => (*stride_bytes, *base_bytes),
    };
    if best_stride <= 0 {
        return None;
    }

    let j_expr = cap_norm
        .sub(&IdxExpr::constant(1))
        .sub(&IdxExpr::var(inner_iv).normalize_atomic(vars));
    let j_off = j_expr
        .scale(best_stride)
        .add(&IdxExpr::constant(best_base))
        .normalize_atomic(vars);
    let j_plus_1_off = j_expr
        .add(&IdxExpr::constant(1))
        .scale(best_stride)
        .add(&IdxExpr::constant(best_base))
        .normalize_atomic(vars);

    let prev_val_sym = TensorExpr::ScalarParam(format!("{TOPK_SMEM_VAL_PREFIX}{best_region}"));
    let prev_idx_sym = out_region_info.map(|(rid, _, _, _)| {
        IdxExpr::load_int(format!("{TOPK_SMEM_IDX_PREFIX}{rid}"), Vec::new())
    });
    let outer_iv_idx = IdxExpr::var(outer_iv).normalize_atomic(vars);

    let expected_store_count = if out_region_info.is_some() { 4 } else { 2 };
    if stores.len() != expected_store_count {
        return None;
    }

    let mut seen_best_shift = false;
    let mut seen_best_place = false;
    let mut seen_out_shift = false;
    let mut seen_out_place = false;
    let mut common_cmp: Option<(TensorExpr, bool, TopKTieBreak)> = None;

    for st in stores {
        // Every store in the insertion inner loop must be guarded by exactly one float comparison.
        if st.float_guards.len() != 1 {
            return None;
        }
        // The prefix is the outer path plus the canonical inner loop test.
        let extra = st.int_guards.get(known_cmps.len() + 1..)?;
        let shift = match extra {
            [] => false,
            [g] if exact_shift_guard(g, inner_iv, vars) => true,
            _ => return None,
        };
        let (op, ref fl, ref fr) = st.float_guards[0];
        let parsed = parse_smem_topk_cmp(op, fl, fr, &prev_val_sym)?;
        if let Some(ref prev) = common_cmp {
            if *prev != parsed {
                return None;
            }
        } else {
            common_cmp = Some(parsed);
        }
        let (score_expr, _, _) = common_cmp.as_ref()?;
        let off_norm = st.offset.normalize_atomic(vars);

        if st.region_id == best_region && off_norm == j_plus_1_off {
            if i64::from(st.width_bytes) != best_stride
                || st.val_expr != prev_val_sym
                || !shift
                || seen_best_shift
            {
                return None;
            }
            seen_best_shift = true;
        } else if st.region_id == best_region && off_norm == j_off {
            if i64::from(st.width_bytes) != best_stride
                || st.val_expr != *score_expr
                || shift
                || seen_best_place
            {
                return None;
            }
            seen_best_place = true;
        } else if let Some((out_rid, out_stride, out_base, _)) = out_region_info
            && st.region_id == out_rid
        {
            if i64::from(st.width_bytes) != out_stride {
                return None;
            }
            let out_j_off = j_expr
                .scale(out_stride)
                .add(&IdxExpr::constant(out_base))
                .normalize_atomic(vars);
            let out_j_plus_1_off = j_expr
                .add(&IdxExpr::constant(1))
                .scale(out_stride)
                .add(&IdxExpr::constant(out_base))
                .normalize_atomic(vars);
            let st_idx = st.val_idx.as_ref()?.normalize_atomic(vars);
            if off_norm == out_j_plus_1_off {
                if Some(&st_idx) != prev_idx_sym.as_ref() || !shift || seen_out_shift {
                    return None;
                }
                seen_out_shift = true;
            } else if off_norm == out_j_off {
                if st_idx != outer_iv_idx || shift || seen_out_place {
                    return None;
                }
                seen_out_place = true;
            } else {
                return None;
            }
        } else {
            return None;
        }
    }

    if !seen_best_shift || !seen_best_place {
        return None;
    }
    if out_region_info.is_some() && (!seen_out_shift || !seen_out_place) {
        return None;
    }

    let (score_expr, largest, tie_break) = common_cmp?;
    if !matches!(&score_expr, TensorExpr::Load { .. })
        || super::expr::expr_mentions_var(&score_expr, inner_iv)
    {
        return None;
    }
    let outer_lo_norm = outer_lo.normalize_atomic(vars);
    let outer_hi_norm = outer_hi.normalize_atomic(vars);

    // Verify initialization of `s_best` (and `s_out` when chaining from a prior `TopKArray`).
    let out_lo = match best_init {
        SmemTopKInit::SentinelInf {
            neg_inf,
            init_lo,
            init_hi,
            ..
        } => {
            if *neg_inf != largest
                || !outer_lo_norm.is_zero()
                || !init_lo.normalize_atomic(vars).is_zero()
                || !provably_idx_ge(init_hi, &cap_norm, known_cmps, vars, spec)
                || !provably_idx_ge(&outer_hi_norm, &cap_norm, known_cmps, vars, spec)
            {
                return None;
            }
            IdxExpr::zero()
        }
        SmemTopKInit::PriorTopK {
            output: TopKOutputKind::Value,
            largest: p_lg,
            tie_break: p_tb,
            bound_id: p_bid,
            lo: p_lo,
            hi: p_hi,
            cap: p_cap,
            body: p_body,
            ..
        } => {
            if *p_lg != largest
                || (*p_tb != tie_break && out_region_info.is_some())
                || p_hi.normalize_atomic(vars) != outer_lo_norm
                || p_cap.normalize_atomic(vars) != cap_norm
                || !provably_idx_ge(&outer_hi_norm, &outer_lo_norm, known_cmps, vars, spec)
                || subst_var(&score_expr, outer_iv, &IdxExpr::bound(*p_bid)) != *p_body
            {
                return None;
            }
            if let Some((_, _, _, out_init_opt)) = out_region_info {
                let Some(SmemTopKInit::PriorTopK {
                    output: TopKOutputKind::Index,
                    largest: o_lg,
                    tie_break: o_tb,
                    bound_id: o_bid,
                    lo: o_lo,
                    hi: o_hi,
                    cap: o_cap,
                    body: o_body,
                    ..
                }) = out_init_opt
                else {
                    return None;
                };
                if *o_lg != largest
                    || *o_tb != tie_break
                    || o_lo.normalize_atomic(vars) != p_lo.normalize_atomic(vars)
                    || o_hi.normalize_atomic(vars) != outer_lo_norm
                    || o_cap.normalize_atomic(vars) != cap_norm
                    || subst_var(&score_expr, outer_iv, &IdxExpr::bound(*o_bid)) != *o_body
                {
                    return None;
                }
            }
            p_lo.clone()
        }
        SmemTopKInit::PriorTopK {
            output: TopKOutputKind::Index,
            ..
        } => return None,
    };

    Some(SmemTopKResult {
        best_region,
        best_base,
        best_stride,
        out_region: out_region_info.map(|(rid, stride, base, _)| (rid, base, stride)),
        largest,
        tie_break,
        lo: out_lo,
        hi: outer_hi.clone(),
        cap: cap.clone(),
        body: score_expr,
    })
}
