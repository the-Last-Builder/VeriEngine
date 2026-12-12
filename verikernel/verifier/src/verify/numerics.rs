//! CFG fixed-point numerical safety verification (`numerics` domain):
//! - `NumericsMode::ExactBitwise` rejection of `.approx` PTX instructions.
//! - Loop-carried and cross-lane reduction 16-bit accumulator overflow detection under `min_acc_dtype == f32`.
//! - Sound CFG worklist fixed-point `FloatBound` dataflow (with 1-step loop widening, `@%p`
//!   predication join, `+Inf`-safe `rcp`/`rsqrt`, `ImmInt => Unknown`, and `ex2` underflow safety)
//!   checking `rsqrt`, `sqrt`, `rcp`, and floating-point `div` (`f16`/`bf16`/`f32`/`f64`).

use super::{Domain, FailureDiagnostic};
use crate::ptx::VarTable;
use crate::ptx::ast::{Operand, PtxInst, ptx_load_store_bytes};
use crate::ptx::cfg::CanonicalLoopShape;
use crate::ptx::lower::{LoopHeaderMeta, LoweredKernel};
use crate::ptx::sym::expr_subst_var;
use crate::spec::{NumericsMode, OpSpec, SpecDType};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use verikernel_core::ir::{AtomicOp, CmpOp, LinearExpr};

const MIN_POS_NORMAL_F64: f64 = f32::MIN_POSITIVE as f64;
const MIN_POS_NORMAL_F16: f64 = 6.103_515_625e-5;

/// Conservative IEEE-754 floating-point abstract domain.
///
/// Explicitly tracks overflow-to-`+Inf` (`is_finite == false`) separately from `pos_lb`:
/// - `x * x` (with `x.is_finite`) yields `non_neg = true, is_finite = false` (may overflow to `+Inf`).
/// - `x * x + eps` (with finite `eps >= f32::MIN_POSITIVE`) yields `non_neg = true, pos_lb = Some(eps)`:
///   safe as an `rsqrt`/`rcp` denominator (never `0.0` or `NaN`), while `rcp(x*x + eps)` yields
///   `pos_lb = None` unless the input was ALSO `is_finite` (because `rcp(+Inf) == 0.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct FloatBound {
    /// Guaranteed not NaN and `>= 0.0` (may be `+Inf` unless `is_finite`).
    non_neg: bool,
    /// Guaranteed not NaN (may be finite or `+/-Inf`).
    not_nan: bool,
    /// Guaranteed finite (neither NaN nor `+/-Inf`).
    is_finite: bool,
    /// Guaranteed lower bound `v >= lb >= f32::MIN_POSITIVE` (never NaN; may be `+Inf` if `!is_finite`).
    pos_lb: Option<f64>,
    /// Guaranteed finite non-zero value (`|v| >= f32::MIN_POSITIVE`, including negative constants).
    non_zero_finite: bool,
    /// True if initialized to `-Inf` or a finite negative sentinel (`<= -1e10`, e.g. online-softmax `m_init`).
    is_neg_sentinel: bool,
    /// When set, holds raw bits loaded from a `require_finite` global float buffer of this dtype,
    /// awaiting a matching `cvt.<dst>.<src>` before being promoted to `finite_any()`.
    loaded_dtype: Option<SpecDType>,
}

impl FloatBound {
    fn unknown() -> Self {
        Self {
            non_neg: false,
            not_nan: false,
            is_finite: false,
            pos_lb: None,
            non_zero_finite: false,
            is_neg_sentinel: false,
            loaded_dtype: None,
        }
    }

    fn finite_any() -> Self {
        Self {
            non_neg: false,
            not_nan: true,
            is_finite: true,
            pos_lb: None,
            non_zero_finite: false,
            is_neg_sentinel: false,
            loaded_dtype: None,
        }
    }

    fn from_f64_const(v: f64) -> Self {
        if v.is_nan() {
            return Self::unknown();
        }
        if v == f64::NEG_INFINITY {
            return Self {
                non_neg: false,
                not_nan: true,
                is_finite: false,
                pos_lb: None,
                non_zero_finite: false,
                is_neg_sentinel: true,
                loaded_dtype: None,
            };
        }
        if v == f64::INFINITY {
            return Self {
                non_neg: true,
                not_nan: true,
                is_finite: false,
                pos_lb: Some(1.0),
                non_zero_finite: false,
                is_neg_sentinel: false,
                loaded_dtype: None,
            };
        }
        Self {
            non_neg: v >= 0.0,
            not_nan: true,
            is_finite: true,
            pos_lb: (v >= MIN_POS_NORMAL_F64).then_some(v),
            non_zero_finite: v.abs() >= MIN_POS_NORMAL_F64,
            is_neg_sentinel: v <= -1e10,
            loaded_dtype: None,
        }
    }

    fn meet(a: Self, b: Self) -> Self {
        let pos_lb = match (a.pos_lb, b.pos_lb) {
            (Some(x), Some(y)) => Some(x.min(y)),
            _ => None,
        };
        let is_finite = a.is_finite && b.is_finite;
        // Conservative meet for non-zero finite: preserved when both are strictly positive finite
        // or identical negative finite constants.
        let non_zero_finite = (pos_lb.is_some() && is_finite) || (a == b && a.non_zero_finite);
        let loaded_dtype = if a.loaded_dtype == b.loaded_dtype {
            a.loaded_dtype
        } else {
            None
        };
        Self {
            non_neg: a.non_neg && b.non_neg,
            not_nan: a.not_nan && b.not_nan,
            is_finite,
            pos_lb,
            non_zero_finite,
            is_neg_sentinel: a.is_neg_sentinel && b.is_neg_sentinel,
            loaded_dtype,
        }
    }

    /// 1-step widening at loop headers: if a positive lower bound shrinks across a back-edge,
    /// widen `pos_lb` immediately to `None` to guarantee convergence in <= 3 passes.
    fn widen_loop(prev: Self, incoming: Self) -> Self {
        let mut joined = Self::meet(prev, incoming);
        if let (Some(old_lb), Some(new_lb)) = (prev.pos_lb, joined.pos_lb)
            && new_lb < old_lb
        {
            joined.pos_lb = None;
            joined.non_zero_finite = false;
        }
        joined
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SoftmaxTag {
    /// Result of `shfl.sync.bfly` with power-of-two `xor_mask`, full-warp clamp, and `0xffff_ffff` mask.
    ShflBfly { src_reg: String, xor_mask: u32 },
    /// Intra-tile maximum over leaf score registers and warp-butterfly XOR masks (both unioned).
    TileMax {
        leaf_scores: BTreeSet<String>,
        shfl_masks: BTreeSet<u32>,
    },
    /// Result of `max(m_old, score_or_tile_max)`.
    MaxOf {
        m_old: Option<String>,
        required_scores: BTreeSet<String>,
        live_scores: BTreeSet<String>,
        required_shfl_masks: BTreeSet<u32>,
    },
    /// Difference `m_old - m_new` (optionally multiplied by positive finite scale).
    AlphaDiff { m_new: String },
    /// Difference `score - m_new` (optionally multiplied by positive finite scale).
    ProbDiff { m_new: String, score: String },
    /// `ex2(m_old - m_new)`.
    Alpha { m_new: String },
    /// Sum / warp-butterfly reduction of `ex2(score - m_new)` terms.
    Prob {
        m_new: String,
        covered_scores: BTreeSet<String>,
        covered_shfl_masks: BTreeSet<u32>,
    },
    /// Intermediate `l_old * alpha`.
    ScaledDenom { m_new: String, l_was_valid: bool },
}

fn score_leaves_and_masks(
    reg: &str,
    tags: &BTreeMap<String, SoftmaxTag>,
) -> (BTreeSet<String>, BTreeSet<u32>) {
    if let Some(SoftmaxTag::TileMax {
        leaf_scores,
        shfl_masks,
    }) = tags.get(reg)
    {
        (leaf_scores.clone(), shfl_masks.clone())
    } else {
        let mut set = BTreeSet::new();
        set.insert(reg.to_string());
        (set, BTreeSet::new())
    }
}

fn invalidate_stale_softmax_tags(tags: &mut BTreeMap<String, SoftmaxTag>, written_reg: &str) {
    let mut to_remove = Vec::new();
    for (k, tag) in tags.iter_mut() {
        if k == written_reg {
            continue;
        }
        match tag {
            SoftmaxTag::ShflBfly { src_reg, .. } if src_reg == written_reg => {
                to_remove.push(k.clone());
            }
            SoftmaxTag::TileMax { leaf_scores, .. } if leaf_scores.contains(written_reg) => {
                to_remove.push(k.clone());
            }
            SoftmaxTag::MaxOf {
                m_old, live_scores, ..
            } => {
                if m_old.as_deref() == Some(written_reg) {
                    *m_old = None;
                }
                live_scores.remove(written_reg);
            }
            SoftmaxTag::AlphaDiff { m_new }
            | SoftmaxTag::ProbDiff { m_new, .. }
            | SoftmaxTag::Alpha { m_new }
            | SoftmaxTag::Prob { m_new, .. }
            | SoftmaxTag::ScaledDenom { m_new, .. }
                if m_new == written_reg =>
            {
                to_remove.push(k.clone());
            }
            _ => {}
        }
    }
    for k in to_remove {
        tags.remove(&k);
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct BlockState {
    bounds: BTreeMap<String, FloatBound>,
    tags: BTreeMap<String, SoftmaxTag>,
    /// Registers fed by `shfl` or `ld.shared` (cross-lane reduction inputs).
    from_cross_lane: BTreeSet<String>,
}

impl BlockState {
    fn meet(a: &Self, b: &Self) -> Self {
        let mut bounds = BTreeMap::new();
        for (k, &va) in &a.bounds {
            if let Some(&vb) = b.bounds.get(k) {
                bounds.insert(k.clone(), FloatBound::meet(va, vb));
            }
        }
        let mut tags = BTreeMap::new();
        for (k, ta) in &a.tags {
            if b.tags.get(k) == Some(ta) {
                tags.insert(k.clone(), ta.clone());
            }
        }
        let from_cross_lane: BTreeSet<String> = a
            .from_cross_lane
            .union(&b.from_cross_lane)
            .cloned()
            .collect();
        Self {
            bounds,
            tags,
            from_cross_lane,
        }
    }

    fn widen_loop(prev: &Self, incoming: &Self) -> Self {
        let mut bounds = BTreeMap::new();
        for (k, &va) in &prev.bounds {
            if let Some(&vb) = incoming.bounds.get(k) {
                bounds.insert(k.clone(), FloatBound::widen_loop(va, vb));
            }
        }
        let mut tags = BTreeMap::new();
        for (k, ta) in &prev.tags {
            if incoming.tags.get(k) == Some(ta) {
                tags.insert(k.clone(), ta.clone());
            }
        }
        let from_cross_lane: BTreeSet<String> = prev
            .from_cross_lane
            .union(&incoming.from_cross_lane)
            .cloned()
            .collect();
        Self {
            bounds,
            tags,
            from_cross_lane,
        }
    }
}

/// Runs CFG fixed-point numerical safety verification on the lowered kernel.
pub fn check_numerics(lowered: &LoweredKernel, spec: &OpSpec) -> Vec<FailureDiagnostic> {
    let mut diags = Vec::new();
    let cfg = &lowered.cfg;
    if cfg.blocks.is_empty() {
        return diags;
    }

    // Identify blocks inside any canonical non-spin loop (for 16-bit accumulator checks).
    let mut loop_body_blocks: BTreeSet<usize> = BTreeSet::new();
    let mut non_empty_loop_exits: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (&header, nodes) in &cfg.loops {
        match cfg.loop_shapes.get(&header) {
            Some(CanonicalLoopShape::MbarrierSpin { .. }) => continue,
            Some(CanonicalLoopShape::PreTested { exit_bb }) => {
                loop_body_blocks.extend(nodes.iter().copied());
                if let Some(meta) = lowered.sites.loop_headers.get(&header)
                    && loop_executes_at_least_once(
                        meta,
                        &lowered.var_table,
                        &lowered.sites.clamp_raw_lower,
                    )
                {
                    // When the loop is provably entered >= 1 time, the 0-trip edge
                    // `header -> exit_bb` is infeasible; post-loop state comes from post-body.
                    non_empty_loop_exits.insert((header, *exit_bb));
                }
            }
            Some(CanonicalLoopShape::BottomTested {
                exit_bb,
                header_has_exit,
                ..
            }) => {
                loop_body_blocks.extend(nodes.iter().copied());
                // Pure bottom-tested `do-while` loops (`!header_has_exit`, including 1-block loops)
                // always execute the body before the latch exits, so no 0-trip bypass edge exists.
                if *header_has_exit
                    && let Some(meta) = lowered.sites.loop_headers.get(&header)
                    && loop_executes_at_least_once(
                        meta,
                        &lowered.var_table,
                        &lowered.sites.clamp_raw_lower,
                    )
                {
                    non_empty_loop_exits.insert((header, *exit_bb));
                }
            }
            None => {
                loop_body_blocks.extend(nodes.iter().copied());
            }
        }
    }

    // Compute CFG fixed-point block entry states.
    let n = cfg.blocks.len();
    let mut in_states: Vec<Option<BlockState>> = vec![None; n];
    in_states[0] = Some(BlockState::default());
    // For provably non-empty loops (`>= 1` iteration), track post-body back-edge state separately
    // so `exit_bb` does not get polluted by the infeasible 0-trip pre-loop edge.
    let mut non_empty_post_body: BTreeMap<usize, BlockState> = BTreeMap::new();

    let mut worklist: VecDeque<usize> = VecDeque::new();
    worklist.push_back(0);
    let mut visited_iters = 0usize;
    let max_iters = n.saturating_mul(16).saturating_add(64);

    while let Some(bb_idx) = worklist.pop_front() {
        visited_iters += 1;
        if visited_iters > max_iters {
            break;
        }
        let Some(mut st) = in_states[bb_idx].clone() else {
            continue;
        };

        for inst in cfg.blocks[bb_idx].insts(&lowered.entry) {
            transfer_inst(inst, &mut st, lowered, spec);
        }

        for succ in cfg.blocks[bb_idx].successors() {
            let is_back = cfg.back_edges.contains(&(bb_idx, succ));
            if non_empty_loop_exits.contains(&(bb_idx, succ)) {
                // Only propagate post-body state (evaluated through header insts) into `exit_bb`!
                if let Some(mut exit_st) = non_empty_post_body.get(&bb_idx).cloned() {
                    for inst in cfg.blocks[bb_idx].insts(&lowered.entry) {
                        transfer_inst(inst, &mut exit_st, lowered, spec);
                    }
                    let changed = match &in_states[succ] {
                        None => {
                            in_states[succ] = Some(exit_st);
                            true
                        }
                        Some(prev) => {
                            let next = BlockState::meet(prev, &exit_st);
                            if &next != prev {
                                in_states[succ] = Some(next);
                                true
                            } else {
                                false
                            }
                        }
                    };
                    if changed {
                        worklist.push_back(succ);
                    }
                }
                continue;
            }

            if is_back {
                let post_changed = match non_empty_post_body.get(&succ) {
                    None => {
                        non_empty_post_body.insert(succ, st.clone());
                        true
                    }
                    Some(prev) => {
                        let next = BlockState::widen_loop(prev, &st);
                        if &next != prev {
                            non_empty_post_body.insert(succ, next);
                            true
                        } else {
                            false
                        }
                    }
                };
                if post_changed {
                    worklist.push_back(succ);
                }
            }

            let changed = match &in_states[succ] {
                None => {
                    in_states[succ] = Some(st.clone());
                    true
                }
                Some(prev) => {
                    let next = if is_back {
                        BlockState::widen_loop(prev, &st)
                    } else {
                        BlockState::meet(prev, &st)
                    };
                    if &next != prev {
                        in_states[succ] = Some(next);
                        true
                    } else {
                        false
                    }
                }
            };
            if changed {
                worklist.push_back(succ);
            }
        }
    }

    // Final single verification pass over converged block-entry states.
    let require_f32_acc = spec.numerics.min_acc_dtype == SpecDType::F32;
    let exact_bitwise = spec.numerics.mode == NumericsMode::ExactBitwise;

    for (bb_idx, bb) in cfg.blocks.iter().enumerate() {
        let Some(mut st) = in_states[bb_idx].clone() else {
            continue;
        };
        let in_loop = loop_body_blocks.contains(&bb_idx);

        for inst in bb.insts(&lowered.entry) {
            let op = inst.opcode.as_str();
            let src_line = lowered.origins.source_line(inst.site_id);

            // 1. ExactBitwise mode forbids `.approx` instructions.
            if exact_bitwise && inst.modifiers.iter().any(|m| m == "approx") {
                diags.push(FailureDiagnostic {
                    domain: Domain::Numerics,
                    code: "ApproxInstructionInExactBitwise".to_string(),
                    line: src_line,
                    message: format!(
                        "approximate instruction `{}` is forbidden under NumericsMode::ExactBitwise",
                        inst.full_mnemonic()
                    ),
                    witness: BTreeMap::new(),
                });
            }

            // 2. 16-bit float accumulator overflow check in loops, cross-lane reductions, and atomics.
            if require_f32_acc
                && matches!(op, "add" | "fma" | "mad")
                && inst
                    .modifiers
                    .iter()
                    .any(|m| matches!(m.as_str(), "f16" | "f16x2" | "bf16" | "bf16x2"))
            {
                let uses_cross_lane = inst
                    .operands
                    .iter()
                    .skip(1)
                    .any(|o| matches!(o, Operand::Reg(r) if st.from_cross_lane.contains(r)));
                if in_loop || uses_cross_lane {
                    diags.push(FailureDiagnostic {
                        domain: Domain::Numerics,
                        code: "LowPrecisionAccumulatorOverflow".to_string(),
                        line: src_line,
                        message: format!(
                            "instruction `{}` accumulates in 16-bit float inside a loop/reduction under min_acc_dtype=f32",
                            inst.full_mnemonic()
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
            if require_f32_acc && matches!(op, "atom" | "red") {
                let is_low_prec_float_add = lowered
                    .sites
                    .atomic_sites
                    .get(&inst.site_id)
                    .is_some_and(|am| {
                        am.op == AtomicOp::Add
                            && matches!(am.dtype.as_str(), "f16" | "f16x2" | "bf16" | "bf16x2")
                    })
                    || (inst.has_modifier("add")
                        && inst
                            .modifiers
                            .iter()
                            .any(|m| matches!(m.as_str(), "f16" | "f16x2" | "bf16" | "bf16x2")));
                if is_low_prec_float_add {
                    diags.push(FailureDiagnostic {
                        domain: Domain::Numerics,
                        code: "LowPrecisionAccumulatorOverflow".to_string(),
                        line: src_line,
                        message: format!(
                            "atomic accumulation `{}` uses 16-bit floating-point precision under min_acc_dtype=f32",
                            inst.full_mnemonic()
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }

            // 3. Domain safety checks for `rsqrt`, `sqrt`, `rcp`, and floating-point `div`.
            if op == "rsqrt"
                && let Some(src) = inst.operands.get(1)
            {
                let b = eval_operand_bound(src, &st);
                if b.pos_lb.is_none() {
                    diags.push(FailureDiagnostic {
                        domain: Domain::Numerics,
                        code: "UnguardedRsqrtDenominator".to_string(),
                        line: src_line,
                        message: format!(
                            "`{}` operand `{src}` is not provably strictly positive normal (> 0); add positive epsilon before rsqrt",
                            inst.full_mnemonic()
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
            if op == "sqrt"
                && let Some(src) = inst.operands.get(1)
            {
                let b = eval_operand_bound(src, &st);
                if !b.non_neg {
                    diags.push(FailureDiagnostic {
                        domain: Domain::Numerics,
                        code: "UnguardedSqrtOperand".to_string(),
                        line: src_line,
                        message: format!(
                            "`{}` operand `{src}` is not provably non-negative (>= 0)",
                            inst.full_mnemonic()
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
            if op == "rcp"
                && let Some(src) = inst.operands.get(1)
            {
                let b = eval_operand_bound(src, &st);
                if b.pos_lb.is_none() && !b.non_zero_finite {
                    diags.push(FailureDiagnostic {
                        domain: Domain::Numerics,
                        code: "UnguardedFloatDivision".to_string(),
                        line: src_line,
                        message: format!(
                            "`{}` denominator `{src}` is not provably non-zero",
                            inst.full_mnemonic()
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
            if op == "div"
                && inst
                    .modifiers
                    .iter()
                    .any(|m| matches!(m.as_str(), "f16" | "bf16" | "f32" | "f64"))
                && let Some(denom) = inst.operands.get(2)
            {
                let b = eval_operand_bound(denom, &st);
                if b.pos_lb.is_none() && !b.non_zero_finite {
                    diags.push(FailureDiagnostic {
                        domain: Domain::Numerics,
                        code: "UnguardedFloatDivision".to_string(),
                        line: src_line,
                        message: format!(
                            "`{}` denominator `{denom}` is not provably non-zero",
                            inst.full_mnemonic()
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }

            transfer_inst(inst, &mut st, lowered, spec);
        }
    }

    diags
}

/// Checks whether a canonical loop header is guaranteed to execute at least 1 iteration from
/// static `VarTable` bounds (`init < limit` or `init <= limit`).
fn loop_executes_at_least_once(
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
        // Check clamped non-negative init `max(qv + c, 0)` where `c <= 0`, `qv >= 0` against `iv <= qv` / `iv < qv + 1`.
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
        // Substitute `iv_id -> init_e` into `cond` and check if provably true!
        let lhs_init = expr_subst_var(&cond.lhs, *iv_id, init_e);
        let rhs_init = expr_subst_var(&cond.rhs, *iv_id, init_e);
        let diff = crate::ptx::sym::expr_sub(&rhs_init, &lhs_init);
        match cond.op {
            CmpOp::Lt if vars.expr_min_val(&diff).is_some_and(|m| m >= 1) => return true,
            CmpOp::Le if vars.expr_min_val(&diff).is_some_and(|m| m >= 0) => return true,
            _ => {}
        }
    }
    false
}

fn eval_operand_bound(op: &Operand, st: &BlockState) -> FloatBound {
    match op {
        Operand::ImmF32Bits(bits) => FloatBound::from_f64_const(f64::from(f32::from_bits(*bits))),
        Operand::ImmF64Bits(bits) => FloatBound::from_f64_const(f64::from_bits(*bits)),
        // Raw integer literals in float instructions (e.g. `mov.b32 %f0, 0x80000000`) are NEVER
        // treated as positive floats!
        Operand::ImmInt(_) => FloatBound::unknown(),
        Operand::Reg(r) => st
            .bounds
            .get(r)
            .copied()
            .unwrap_or_else(FloatBound::unknown),
        _ => FloatBound::unknown(),
    }
}

fn is_float_inst(inst: &PtxInst) -> bool {
    inst.modifiers.iter().any(|m| {
        matches!(
            m.as_str(),
            "f16" | "f16x2" | "bf16" | "bf16x2" | "f32" | "f64"
        )
    })
}

fn is_f16_inst(inst: &PtxInst) -> bool {
    inst.modifiers
        .iter()
        .any(|m| matches!(m.as_str(), "f16" | "f16x2"))
}

fn min_pos_normal_for(inst: &PtxInst) -> f64 {
    if is_f16_inst(inst) {
        MIN_POS_NORMAL_F16
    } else {
        MIN_POS_NORMAL_F64
    }
}

fn global_float_buffer_dtype(
    inst: &PtxInst,
    lane_count: u32,
    lowered: &LoweredKernel,
    spec: &OpSpec,
) -> Option<SpecDType> {
    let site = lowered.sites.global_sites.get(&inst.site_id)?;
    let dtype = spec.params.iter().find_map(|p| match p {
        crate::spec::ParamSpec::Buffer { name, dtype, .. }
            if name == &site.buf_name
                && matches!(dtype, SpecDType::F32 | SpecDType::F16 | SpecDType::Bf16) =>
        {
            Some(*dtype)
        }
        _ => None,
    })?;
    let expected_bytes = dtype.elem_bytes().saturating_mul(lane_count.max(1));
    (ptx_load_store_bytes(inst) == Some(expected_bytes)).then_some(dtype)
}

fn ptx_float_mod_matches_dtype(inst: &PtxInst, dt: SpecDType) -> bool {
    match dt {
        SpecDType::F32 => inst.has_modifier("f32"),
        SpecDType::F16 => inst.has_modifier("f16"),
        SpecDType::Bf16 => inst.has_modifier("bf16"),
        _ => false,
    }
}

fn transfer_inst(inst: &PtxInst, st: &mut BlockState, lowered: &LoweredKernel, spec: &OpSpec) {
    let Some(dst_op) = inst.operands.first() else {
        return;
    };
    let mut dst_regs = Vec::new();
    match dst_op {
        Operand::Reg(r) if r != "_" => dst_regs.push(r.as_str()),
        Operand::DualReg(r, _) if r != "_" => dst_regs.push(r.as_str()),
        Operand::Tuple(items) => {
            for it in items {
                if let Operand::Reg(r) = it
                    && r != "_"
                {
                    dst_regs.push(r.as_str());
                }
            }
        }
        _ => return,
    }
    if dst_regs.is_empty() {
        return;
    }

    let op = inst.opcode.as_str();
    let is_cross_lane_src = op == "shfl"
        || (op == "ld" && lowered.sites.shared_sites.contains_key(&inst.site_id))
        || (op == "atom"
            && lowered
                .sites
                .atomic_sites
                .get(&inst.site_id)
                .is_some_and(|a| !a.is_global));
    if is_cross_lane_src {
        for &r in &dst_regs {
            st.from_cross_lane.insert(r.to_string());
        }
    }

    let mut new_tag: Option<SoftmaxTag> = None;
    let min_norm = min_pos_normal_for(inst);
    let computed = match op {
        "ld" if lowered.sites.global_sites.contains_key(&inst.site_id) => {
            if spec.numerics.require_finite
                && let Some(dt) =
                    global_float_buffer_dtype(inst, dst_regs.len() as u32, lowered, spec)
            {
                if is_float_inst(inst) {
                    if ptx_float_mod_matches_dtype(inst, dt) {
                        FloatBound::finite_any()
                    } else {
                        FloatBound::unknown()
                    }
                } else {
                    // Raw bit load (e.g. `ld.global.b16`) requires a matching `cvt.<dst>.<src>` before
                    // being promoted to finite float (prevents silent bf16 <-> f16 bit punning).
                    FloatBound {
                        loaded_dtype: Some(dt),
                        ..FloatBound::unknown()
                    }
                }
            } else {
                FloatBound::unknown()
            }
        }
        "mov" => inst
            .operands
            .get(1)
            .map_or_else(FloatBound::unknown, |o| eval_operand_bound(o, st)),
        "cvt" => {
            let dtypes: Vec<&str> = inst
                .modifiers
                .iter()
                .map(String::as_str)
                .filter(|m| {
                    matches!(
                        *m,
                        "f16"
                            | "f16x2"
                            | "bf16"
                            | "bf16x2"
                            | "f32"
                            | "f64"
                            | "u8"
                            | "u16"
                            | "u32"
                            | "u64"
                            | "s8"
                            | "s16"
                            | "s32"
                            | "s64"
                            | "e4m3"
                            | "e4m3x2"
                            | "e2m1"
                            | "e2m1x2"
                            | "ue8m0"
                            | "ue8m0x2"
                    )
                })
                .collect();
            if let (Some(&dst_ty), Some(&src_ty), Some(src)) =
                (dtypes.first(), dtypes.get(1), inst.operands.get(1))
            {
                // 3-operand packed narrowing conversions (`cvt.rn.{bf16x2,f16x2,e2m1x2,e4m3x2,ue8m0x2}.f32 d, hi, lo`).
                if matches!(dst_ty, "bf16x2" | "f16x2" | "e2m1x2" | "e4m3x2" | "ue8m0x2")
                    && let Some(src2) = inst.operands.get(2)
                {
                    let ba = eval_operand_bound(src, st);
                    let bb = eval_operand_bound(src2, st);
                    let satfinite = inst.has_modifier("satfinite");
                    if dst_ty == "e2m1x2" {
                        // `e2m1` has no Inf/NaN encoding; `.satfinite` always yields finite values.
                        FloatBound {
                            non_neg: ba.non_neg && bb.non_neg,
                            not_nan: true,
                            is_finite: true,
                            pos_lb: None,
                            non_zero_finite: false,
                            is_neg_sentinel: false,
                            loaded_dtype: None,
                        }
                    } else if dst_ty == "ue8m0x2" && satfinite {
                        // Every `.satfinite` non-NaN `ue8m0` code represents `2^(e - 127)` for `e in 0..=254`,
                        // which is strictly positive and finite (`>= 2^-127 > 0`).
                        let nn = ba.not_nan && bb.not_nan;
                        FloatBound {
                            non_neg: nn,
                            not_nan: nn,
                            is_finite: nn,
                            pos_lb: None,
                            non_zero_finite: nn,
                            is_neg_sentinel: false,
                            loaded_dtype: None,
                        }
                    } else if dst_ty == "e4m3x2" && satfinite {
                        let nn = ba.not_nan && bb.not_nan;
                        FloatBound {
                            non_neg: ba.non_neg && bb.non_neg,
                            not_nan: nn,
                            is_finite: nn,
                            pos_lb: None,
                            non_zero_finite: false,
                            is_neg_sentinel: false,
                            loaded_dtype: None,
                        }
                    } else {
                        FloatBound {
                            non_neg: ba.non_neg && bb.non_neg,
                            not_nan: ba.not_nan && bb.not_nan,
                            is_finite: satfinite && ba.not_nan && bb.not_nan,
                            pos_lb: None,
                            non_zero_finite: false,
                            is_neg_sentinel: false,
                            loaded_dtype: None,
                        }
                    }
                } else if dst_ty == "f32" && src_ty == "f32" && inst.has_modifier("sat") {
                    // `cvt.sat.f32.f32`: clamps to `[0.0, 1.0]` with `NaN -> 0.0` per PTX ISA.
                    let b = eval_operand_bound(src, st);
                    FloatBound {
                        non_neg: true,
                        not_nan: true,
                        is_finite: true,
                        pos_lb: b.pos_lb.map(|lb| lb.min(1.0)).filter(|&v| v >= min_norm),
                        non_zero_finite: b.pos_lb.is_some(),
                        is_neg_sentinel: false,
                        loaded_dtype: None,
                    }
                } else {
                    let b = eval_operand_bound(src, st);
                    if let Some(dt) = b.loaded_dtype {
                        let src_matches = matches!(
                            (dt, src_ty),
                            (SpecDType::Bf16, "bf16")
                                | (SpecDType::F16, "f16")
                                | (SpecDType::F32, "f32")
                        );
                        let widens = matches!(dst_ty, "f32" | "f64") || dst_ty == src_ty;
                        if src_matches && widens {
                            FloatBound::finite_any()
                        } else {
                            FloatBound::unknown()
                        }
                    } else {
                        let widens = (dst_ty == "f64"
                            && matches!(src_ty, "f16" | "bf16" | "f32" | "f64"))
                            || (dst_ty == "f32" && matches!(src_ty, "f16" | "bf16" | "f32"))
                            || (dst_ty == "bf16x2" && src_ty == "ue8m0x2");
                        FloatBound {
                            non_neg: b.non_neg,
                            not_nan: b.not_nan,
                            is_finite: b.is_finite && widens,
                            pos_lb: if widens { b.pos_lb } else { None },
                            non_zero_finite: if widens { b.non_zero_finite } else { false },
                            is_neg_sentinel: b.is_neg_sentinel && widens,
                            loaded_dtype: None,
                        }
                    }
                }
            } else {
                FloatBound::unknown()
            }
        }
        "copysign" if is_float_inst(inst) => {
            // PTX order: sign from `op[1]` (`a`), magnitude from `op[2]` (`b`).
            if let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) {
                let ba = eval_operand_bound(a, st);
                let bb = eval_operand_bound(b, st);
                let guaranteed_pos_sign = ba.pos_lb.is_some();
                FloatBound {
                    non_neg: guaranteed_pos_sign && bb.not_nan,
                    not_nan: bb.not_nan,
                    is_finite: bb.is_finite,
                    pos_lb: if guaranteed_pos_sign {
                        bb.pos_lb.filter(|&v| v >= min_norm)
                    } else {
                        None
                    },
                    non_zero_finite: bb.non_zero_finite,
                    is_neg_sentinel: false,
                    loaded_dtype: None,
                }
            } else {
                FloatBound::unknown()
            }
        }
        "abs" if is_float_inst(inst) => {
            let b = inst
                .operands
                .get(1)
                .map_or_else(FloatBound::unknown, |o| eval_operand_bound(o, st));
            FloatBound {
                non_neg: b.not_nan || b.is_finite || b.non_neg,
                not_nan: b.not_nan || b.is_finite || b.non_neg,
                is_finite: b.is_finite,
                pos_lb: b.pos_lb.filter(|&v| v >= min_norm),
                non_zero_finite: b.non_zero_finite && !is_f16_inst(inst),
                is_neg_sentinel: false,
                loaded_dtype: None,
            }
        }
        "max" if is_float_inst(inst) => {
            if let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) {
                let ba = eval_operand_bound(a, st);
                let bb = eval_operand_bound(b, st);
                let nan_prop = inst.modifiers.iter().any(|m| m == "NaN");
                if (!nan_prop || (ba.not_nan && bb.not_nan))
                    && let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b)
                {
                    if let Some(SoftmaxTag::ShflBfly { src_reg, xor_mask }) = st.tags.get(rb)
                        && src_reg == ra
                    {
                        let (leaf_scores, mut shfl_masks) = score_leaves_and_masks(ra, &st.tags);
                        shfl_masks.insert(*xor_mask);
                        new_tag = Some(SoftmaxTag::TileMax {
                            leaf_scores,
                            shfl_masks,
                        });
                    } else if let Some(SoftmaxTag::ShflBfly { src_reg, xor_mask }) = st.tags.get(ra)
                        && src_reg == rb
                    {
                        let (leaf_scores, mut shfl_masks) = score_leaves_and_masks(rb, &st.tags);
                        shfl_masks.insert(*xor_mask);
                        new_tag = Some(SoftmaxTag::TileMax {
                            leaf_scores,
                            shfl_masks,
                        });
                    } else if ba.is_neg_sentinel && !bb.is_neg_sentinel {
                        let (req_scores, req_masks) = score_leaves_and_masks(rb, &st.tags);
                        new_tag = Some(SoftmaxTag::MaxOf {
                            m_old: Some(ra.clone()),
                            live_scores: req_scores.clone(),
                            required_scores: req_scores,
                            required_shfl_masks: req_masks,
                        });
                    } else if bb.is_neg_sentinel && !ba.is_neg_sentinel {
                        let (req_scores, req_masks) = score_leaves_and_masks(ra, &st.tags);
                        new_tag = Some(SoftmaxTag::MaxOf {
                            m_old: Some(rb.clone()),
                            live_scores: req_scores.clone(),
                            required_scores: req_scores,
                            required_shfl_masks: req_masks,
                        });
                    } else if !ba.is_neg_sentinel && !bb.is_neg_sentinel {
                        let (mut leaf_scores, mut shfl_masks) =
                            score_leaves_and_masks(ra, &st.tags);
                        let (lb_scores, lb_masks) = score_leaves_and_masks(rb, &st.tags);
                        leaf_scores.extend(lb_scores);
                        shfl_masks.extend(lb_masks);
                        new_tag = Some(SoftmaxTag::TileMax {
                            leaf_scores,
                            shfl_masks,
                        });
                    } else {
                        let (req_scores, req_masks) = score_leaves_and_masks(rb, &st.tags);
                        new_tag = Some(SoftmaxTag::MaxOf {
                            m_old: Some(ra.clone()),
                            live_scores: req_scores.clone(),
                            required_scores: req_scores,
                            required_shfl_masks: req_masks,
                        });
                    }
                }
                let not_nan = if nan_prop {
                    ba.not_nan && bb.not_nan
                } else {
                    ba.not_nan || bb.not_nan
                };
                let non_neg = if nan_prop {
                    (ba.non_neg || bb.non_neg) && not_nan
                } else {
                    ba.non_neg || bb.non_neg
                };
                let pos_lb = if nan_prop && !not_nan {
                    None
                } else {
                    match (ba.pos_lb, bb.pos_lb) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        (Some(x), None) if bb.is_finite || bb.non_neg => Some(x),
                        (None, Some(y)) if ba.is_finite || ba.non_neg => Some(y),
                        _ => None,
                    }
                    .filter(|&v| v >= min_norm)
                };
                FloatBound {
                    non_neg,
                    not_nan,
                    is_finite: ba.is_finite && bb.is_finite,
                    pos_lb,
                    non_zero_finite: false,
                    // Preserves `is_neg_sentinel` provenance across running `max(m_old, s)` so
                    // online-softmax denominator proof verifies `-Inf` / negative sentinel init!
                    is_neg_sentinel: not_nan && (ba.is_neg_sentinel || bb.is_neg_sentinel),
                    loaded_dtype: None,
                }
            } else {
                FloatBound::unknown()
            }
        }
        "sub" if is_float_inst(inst) => {
            if let (Some(Operand::Reg(a)), Some(Operand::Reg(b))) =
                (inst.operands.get(1), inst.operands.get(2))
                && let Some(SoftmaxTag::MaxOf {
                    m_old, live_scores, ..
                }) = st.tags.get(b)
            {
                if m_old.as_deref() == Some(a.as_str()) {
                    new_tag = Some(SoftmaxTag::AlphaDiff { m_new: b.clone() });
                } else if live_scores.contains(a) {
                    new_tag = Some(SoftmaxTag::ProbDiff {
                        m_new: b.clone(),
                        score: a.clone(),
                    });
                }
            }
            if let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) {
                let ba = eval_operand_bound(a, st);
                let bb = eval_operand_bound(b, st);
                if ba.is_finite && bb.is_finite {
                    FloatBound {
                        non_neg: false,
                        not_nan: true,
                        is_finite: false,
                        pos_lb: None,
                        non_zero_finite: false,
                        is_neg_sentinel: false,
                        loaded_dtype: None,
                    }
                } else {
                    FloatBound::unknown()
                }
            } else {
                FloatBound::unknown()
            }
        }
        "ex2" => {
            let src_op = inst.operands.get(1);
            let src_b = src_op.map_or_else(FloatBound::unknown, |o| eval_operand_bound(o, st));
            if let Some(Operand::Reg(sr)) = src_op {
                match st.tags.get(sr) {
                    Some(SoftmaxTag::AlphaDiff { m_new }) => {
                        new_tag = Some(SoftmaxTag::Alpha {
                            m_new: m_new.clone(),
                        });
                    }
                    Some(SoftmaxTag::ProbDiff { m_new, score }) => {
                        let mut covered_scores = BTreeSet::new();
                        covered_scores.insert(score.clone());
                        new_tag = Some(SoftmaxTag::Prob {
                            m_new: m_new.clone(),
                            covered_scores,
                            covered_shfl_masks: BTreeSet::new(),
                        });
                    }
                    _ => {}
                }
            }
            // Unbounded `ex2(x)` can underflow to `0.0` (e.g. `ex2(-1000.0) == 0.0`) or overflow to `+Inf`,
            // so it is `non_neg = true, pos_lb = None` (NEVER blindly `Pos`!).
            let nn = src_b.not_nan || src_b.is_finite || src_b.non_neg || new_tag.is_some();
            FloatBound {
                non_neg: nn,
                not_nan: nn,
                is_finite: false,
                pos_lb: None,
                non_zero_finite: false,
                is_neg_sentinel: false,
                loaded_dtype: None,
            }
        }
        "rsqrt" => {
            let b = inst
                .operands
                .get(1)
                .map_or_else(FloatBound::unknown, |o| eval_operand_bound(o, st));
            if b.pos_lb.is_some() {
                FloatBound {
                    non_neg: true,
                    not_nan: true,
                    is_finite: true,
                    // `rsqrt(+Inf) == 0.0`, so output is strictly positive ONLY if input is also finite!
                    pos_lb: None,
                    non_zero_finite: false,
                    is_neg_sentinel: false,
                    loaded_dtype: None,
                }
            } else {
                FloatBound::unknown()
            }
        }
        "rcp" => {
            let b = inst
                .operands
                .get(1)
                .map_or_else(FloatBound::unknown, |o| eval_operand_bound(o, st));
            if b.pos_lb.is_some() {
                FloatBound {
                    non_neg: true,
                    not_nan: true,
                    is_finite: true,
                    // `rcp(+Inf) == 0.0`, so `pos_lb` is NOT preserved unless input was also bounded above!
                    pos_lb: None,
                    non_zero_finite: false,
                    is_neg_sentinel: false,
                    loaded_dtype: None,
                }
            } else {
                FloatBound::unknown()
            }
        }
        "sqrt" => {
            let b = inst
                .operands
                .get(1)
                .map_or_else(FloatBound::unknown, |o| eval_operand_bound(o, st));
            FloatBound {
                non_neg: b.non_neg,
                not_nan: b.non_neg,
                is_finite: b.is_finite && b.non_neg,
                pos_lb: b.pos_lb.map(f64::sqrt).filter(|&v| v >= min_norm),
                non_zero_finite: false,
                is_neg_sentinel: false,
                loaded_dtype: None,
            }
        }
        "div" if is_float_inst(inst) => match (inst.operands.get(1), inst.operands.get(2)) {
            (Some(a), Some(b)) => {
                let ba = eval_operand_bound(a, st);
                let bb = eval_operand_bound(b, st);
                let denom_nonzero_finite =
                    bb.is_finite && (bb.pos_lb.is_some() || bb.non_zero_finite);
                if ba.not_nan && denom_nonzero_finite {
                    FloatBound {
                        non_neg: ba.non_neg && bb.non_neg,
                        not_nan: true,
                        is_finite: ba.is_finite && bb.pos_lb.is_some_and(|lb| lb >= 1.0),
                        pos_lb: None,
                        non_zero_finite: false,
                        is_neg_sentinel: false,
                        loaded_dtype: None,
                    }
                } else {
                    FloatBound::unknown()
                }
            }
            _ => FloatBound::unknown(),
        },
        "mul" if is_float_inst(inst) => {
            match (inst.operands.get(1), inst.operands.get(2)) {
                (Some(a), Some(b)) => {
                    // Propagate SoftmaxDiff tag across positive finite `* log2(e)` scaling.
                    if let (Operand::Reg(ra), other) | (other, Operand::Reg(ra)) = (a, b) {
                        let ob = eval_operand_bound(other, st);
                        if ob.pos_lb.is_some()
                            && ob.is_finite
                            && let Some(
                                tag @ (SoftmaxTag::AlphaDiff { .. } | SoftmaxTag::ProbDiff { .. }),
                            ) = st.tags.get(ra)
                        {
                            new_tag = Some(tag.clone());
                        }
                    }
                    // Detect `l_old * alpha` step of online softmax.
                    if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
                        let check_scaled = |l_reg: &str, alpha_reg: &str| {
                            if let Some(SoftmaxTag::Alpha { m_new }) = st.tags.get(alpha_reg) {
                                let lb = st
                                    .bounds
                                    .get(l_reg)
                                    .copied()
                                    .unwrap_or_else(FloatBound::unknown);
                                let m_neg =
                                    st.bounds.get(m_new).is_some_and(|mb| mb.is_neg_sentinel);
                                return Some(SoftmaxTag::ScaledDenom {
                                    m_new: m_new.clone(),
                                    l_was_valid: lb.pos_lb.is_some() || (lb.non_neg && m_neg),
                                });
                            }
                            None
                        };
                        new_tag = new_tag
                            .or_else(|| check_scaled(ra, rb))
                            .or_else(|| check_scaled(rb, ra));
                    }
                    eval_mul_bound(a, b, st, min_norm)
                }
                _ => FloatBound::unknown(),
            }
        }
        "add" if is_float_inst(inst) => match (inst.operands.get(1), inst.operands.get(2)) {
            (Some(a), Some(b)) => {
                if let Some(sb) = try_online_softmax_denom_add(a, b, st) {
                    sb
                } else {
                    if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
                        if let (
                            Some(SoftmaxTag::Prob {
                                m_new,
                                covered_scores,
                                covered_shfl_masks,
                            }),
                            Some(SoftmaxTag::ShflBfly { src_reg, xor_mask }),
                        ) = (st.tags.get(ra), st.tags.get(rb))
                            && src_reg == ra
                        {
                            let mut masks = covered_shfl_masks.clone();
                            masks.insert(*xor_mask);
                            new_tag = Some(SoftmaxTag::Prob {
                                m_new: m_new.clone(),
                                covered_scores: covered_scores.clone(),
                                covered_shfl_masks: masks,
                            });
                        } else if let (
                            Some(SoftmaxTag::ShflBfly { src_reg, xor_mask }),
                            Some(SoftmaxTag::Prob {
                                m_new,
                                covered_scores,
                                covered_shfl_masks,
                            }),
                        ) = (st.tags.get(ra), st.tags.get(rb))
                            && src_reg == rb
                        {
                            let mut masks = covered_shfl_masks.clone();
                            masks.insert(*xor_mask);
                            new_tag = Some(SoftmaxTag::Prob {
                                m_new: m_new.clone(),
                                covered_scores: covered_scores.clone(),
                                covered_shfl_masks: masks,
                            });
                        } else if let (
                            Some(SoftmaxTag::Prob {
                                m_new: ma,
                                covered_scores: sa,
                                covered_shfl_masks: msk_a,
                            }),
                            Some(SoftmaxTag::Prob {
                                m_new: mb,
                                covered_scores: sb,
                                covered_shfl_masks: msk_b,
                            }),
                        ) = (st.tags.get(ra), st.tags.get(rb))
                            && ma == mb
                        {
                            let mut scores = sa.clone();
                            scores.extend(sb.iter().cloned());
                            let masks: BTreeSet<u32> = msk_a.intersection(msk_b).copied().collect();
                            new_tag = Some(SoftmaxTag::Prob {
                                m_new: ma.clone(),
                                covered_scores: scores,
                                covered_shfl_masks: masks,
                            });
                        }
                    }
                    eval_add_bound(
                        eval_operand_bound(a, st),
                        eval_operand_bound(b, st),
                        min_norm,
                    )
                }
            }
            _ => FloatBound::unknown(),
        },
        "fma" | "mad" if is_float_inst(inst) => {
            match (
                inst.operands.get(1),
                inst.operands.get(2),
                inst.operands.get(3),
            ) {
                (Some(a), Some(b), Some(c)) => {
                    if let Some(sb) = try_online_softmax_denom_fma(a, b, c, st) {
                        sb
                    } else {
                        let prod = eval_mul_bound(a, b, st, min_norm);
                        eval_add_bound(prod, eval_operand_bound(c, st), min_norm)
                    }
                }
                _ => FloatBound::unknown(),
            }
        }
        "shfl" => {
            if inst.has_modifier("bfly")
                && let (
                    Some(Operand::Reg(sr)),
                    Some(Operand::ImmInt(bval)),
                    Some(Operand::ImmInt(cval)),
                    Some(Operand::ImmInt(mask)),
                ) = (
                    inst.operands.get(1),
                    inst.operands.get(2),
                    inst.operands.get(3),
                    inst.operands.get(4),
                )
                && matches!(*bval, 1 | 2 | 4 | 8 | 16)
                && (*cval & 0x1f) == 31
                && ((*cval >> 8) & 0x1f) == 0
                && (*mask as u32) == 0xffff_ffff
            {
                new_tag = Some(SoftmaxTag::ShflBfly {
                    src_reg: sr.clone(),
                    xor_mask: *bval as u32,
                });
            }
            // `shfl.sync` preserves finite/non_neg/pos_lb ONLY when source holds across lanes.
            inst.operands
                .get(1)
                .map_or_else(FloatBound::unknown, |o| eval_operand_bound(o, st))
        }
        "selp" => match (inst.operands.get(1), inst.operands.get(2)) {
            (Some(a), Some(b)) => {
                FloatBound::meet(eval_operand_bound(a, st), eval_operand_bound(b, st))
            }
            _ => FloatBound::unknown(),
        },
        _ => FloatBound::unknown(),
    };

    for &r in &dst_regs {
        invalidate_stale_softmax_tags(&mut st.tags, r);
        if inst.guard.is_some() {
            // Predicated write `@%p dst = ...` MUST join with previous register value!
            let prev = st
                .bounds
                .get(r)
                .copied()
                .unwrap_or_else(FloatBound::unknown);
            st.bounds
                .insert(r.to_string(), FloatBound::meet(prev, computed));
            st.tags.remove(r);
        } else {
            st.bounds.insert(r.to_string(), computed);
            match &new_tag {
                Some(tag) => {
                    st.tags.insert(r.to_string(), tag.clone());
                }
                None => {
                    st.tags.remove(r);
                }
            }
        }
    }
}

fn eval_mul_bound(a: &Operand, b: &Operand, st: &BlockState, min_norm: f64) -> FloatBound {
    if a == b {
        let ba = eval_operand_bound(a, st);
        if ba.is_finite || ba.not_nan {
            // `x * x` for any non-NaN `x` (finite or `+/-Inf`) is guaranteed `>= 0.0` and never `NaN`!
            let sq_lb = ba.pos_lb.map(|lb| lb * lb).filter(|&v| v >= min_norm);
            return FloatBound {
                non_neg: true,
                not_nan: true,
                is_finite: false,
                pos_lb: sq_lb,
                non_zero_finite: false,
                is_neg_sentinel: false,
                loaded_dtype: None,
            };
        }
        return FloatBound::unknown();
    }
    let ba = eval_operand_bound(a, st);
    let bb = eval_operand_bound(b, st);
    // Avoid `0.0 * +Inf = NaN`: neither factor can be `0` while the other can be `+Inf`.
    let no_zero_inf_nan =
        (ba.pos_lb.is_some() || bb.is_finite) && (bb.pos_lb.is_some() || ba.is_finite);
    if ba.non_neg && bb.non_neg && no_zero_inf_nan {
        let lb = match (ba.pos_lb, bb.pos_lb) {
            (Some(x), Some(y)) if x * y >= min_norm => Some(x * y),
            _ => None,
        };
        FloatBound {
            non_neg: true,
            not_nan: true,
            is_finite: false,
            pos_lb: lb,
            non_zero_finite: false,
            is_neg_sentinel: false,
            loaded_dtype: None,
        }
    } else if ba.is_finite && bb.is_finite {
        // `finite * finite` can overflow to `+/-Inf` or underflow to `+/-0.0` but NEVER yields `NaN`.
        FloatBound {
            non_neg: false,
            not_nan: true,
            is_finite: false,
            pos_lb: None,
            non_zero_finite: false,
            is_neg_sentinel: false,
            loaded_dtype: None,
        }
    } else {
        FloatBound::unknown()
    }
}

fn eval_add_bound(a: FloatBound, b: FloatBound, min_norm: f64) -> FloatBound {
    if a.non_neg && b.non_neg {
        // Non-negative `+` non-negative can never produce `NaN` (`+Inf + +Inf = +Inf`), and
        // `pos_lb` is lower-bounded by `lb_a + lb_b`!
        let lb_sum = a.pos_lb.unwrap_or(0.0) + b.pos_lb.unwrap_or(0.0);
        FloatBound {
            non_neg: true,
            not_nan: true,
            is_finite: false,
            pos_lb: (lb_sum >= min_norm).then_some(lb_sum),
            non_zero_finite: false,
            is_neg_sentinel: false,
            loaded_dtype: None,
        }
    } else if (a.not_nan && b.is_finite) || (a.is_finite && b.not_nan) {
        // `non-NaN + finite` (`+/-Inf + finite = +/-Inf`, `finite + finite`) NEVER yields `NaN`.
        FloatBound {
            non_neg: false,
            not_nan: true,
            is_finite: false,
            pos_lb: None,
            non_zero_finite: false,
            is_neg_sentinel: false,
            loaded_dtype: None,
        }
    } else {
        FloatBound::unknown()
    }
}

fn prob_covers_max_of(
    m_new: &str,
    covered_scores: &BTreeSet<String>,
    covered_shfl_masks: &BTreeSet<u32>,
    st: &BlockState,
) -> bool {
    let Some(SoftmaxTag::MaxOf {
        required_scores,
        required_shfl_masks,
        ..
    }) = st.tags.get(m_new)
    else {
        return false;
    };
    covered_scores == required_scores && required_shfl_masks.is_subset(covered_shfl_masks)
}

/// Proves `l_new = l_old * alpha + p >= 1.0` when `alpha = ex2((m_old - m_new) * k)` and
/// `p` covers every leaf score and butterfly warp-reduction mask of `m_new = max(m_old, tile_max)`.
fn try_online_softmax_denom_fma(
    a: &Operand,
    b: &Operand,
    c: &Operand,
    st: &BlockState,
) -> Option<FloatBound> {
    let Operand::Reg(rc) = c else {
        return None;
    };
    let SoftmaxTag::Prob {
        m_new: m_p,
        covered_scores,
        covered_shfl_masks,
    } = st.tags.get(rc)?
    else {
        return None;
    };
    if !prob_covers_max_of(m_p, covered_scores, covered_shfl_masks, st) {
        return None;
    }
    let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) else {
        return None;
    };
    let check_pair = |l_reg: &str, alpha_reg: &str| {
        if let Some(SoftmaxTag::Alpha { m_new: m_a }) = st.tags.get(alpha_reg)
            && m_a == m_p
        {
            let lb = st
                .bounds
                .get(l_reg)
                .copied()
                .unwrap_or_else(FloatBound::unknown);
            let m_neg = st.bounds.get(m_a).is_some_and(|mb| mb.is_neg_sentinel);
            if lb.pos_lb.is_some() || (lb.non_neg && m_neg) {
                return Some(FloatBound {
                    non_neg: true,
                    not_nan: true,
                    is_finite: false,
                    pos_lb: Some(1.0),
                    non_zero_finite: false,
                    is_neg_sentinel: false,
                    loaded_dtype: None,
                });
            }
        }
        None
    };
    check_pair(ra, rb).or_else(|| check_pair(rb, ra))
}

fn try_online_softmax_denom_add(a: &Operand, b: &Operand, st: &BlockState) -> Option<FloatBound> {
    let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) else {
        return None;
    };
    let check_pair = |scaled_reg: &str, p_reg: &str| {
        if let (
            Some(SoftmaxTag::ScaledDenom {
                m_new: m_a,
                l_was_valid: true,
            }),
            Some(SoftmaxTag::Prob {
                m_new: m_p,
                covered_scores,
                covered_shfl_masks,
            }),
        ) = (st.tags.get(scaled_reg), st.tags.get(p_reg))
            && m_a == m_p
            && prob_covers_max_of(m_p, covered_scores, covered_shfl_masks, st)
        {
            return Some(FloatBound {
                non_neg: true,
                not_nan: true,
                is_finite: false,
                pos_lb: Some(1.0),
                non_zero_finite: false,
                is_neg_sentinel: false,
                loaded_dtype: None,
            });
        }
        None
    };
    check_pair(ra, rb).or_else(|| check_pair(rb, ra))
}
