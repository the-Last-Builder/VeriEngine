//! CFG fixed-point numerical safety, outward-rounded dyadic interval analysis, and
//! `NaN`/`Inf`-free output certification (`numerics` domain):
//! - `NumericsMode::ExactBitwise` rejection of `.approx` PTX instructions.
//! - Loop-carried and cross-lane reduction 16-bit accumulator overflow detection under `min_acc_dtype == f32`.
//! - Hardware-calibrated outward-rounded dyadic interval propagation over `crate::hw_numerics`
//!   with exact small-trip unrolling, closed-form counted-loop recurrence summaries, and
//!   Verus-gated slice-aware shared-memory propagation (`verified_smem_regions`).
//! - Domain safety gates (`rsqrt`, `sqrt`, `rcp`, float `div`, `lg2`, `sin`/`cos`) and
//!   `NonFiniteOutputStore` certification across `st.global`, `atom.global`/`red.global`
//!   (with concurrent writer multiplicity), and TMA S2G stores.

mod domain;
mod error;
mod exp_range;
mod graph;
mod loops;
mod softmax;
mod transfer;

use super::functional::VerifiedOutputEquiv;
use super::{Domain, FailureDiagnostic};
use domain::{BlockState, FloatInterval, SmemSummary, range_abs_max};
use error::certify_error_tolerance;
pub(super) use graph::StageBounds;
pub(crate) use graph::verify_output_ranges;
pub use graph::{
    GraphNumerics, OutputBound, StateRange, check_graph_numerics, check_state_transition,
};
use loops::{eval_block_insts, extract_loop_trip_bounds, summarize_natural_loop};
use transfer::{
    TransferCtx, eval_float_operand, eval_minmax_est, extract_global_store_value,
    inst_float_format, is_float_inst, min_nonzero_for, min_pos_normal_for,
    ptx_float_mod_matches_dtype, refine_state_for_branch, smem_span_from_offset,
    spec_float_param_est, transfer_inst,
};

use crate::hw_numerics::{Dy, FloatFormat, FloatRoundMode, MAX_MANTISSA_BITS};
use crate::ptx::VarTable;
use crate::ptx::ast::{Operand, PtxInst};
use crate::ptx::cfg::{CanonicalLoopShape, Terminator};
use crate::ptx::lower::{AtomicSiteMeta, LoweredKernel};
use crate::spec::{
    BufferAccess, ErrorTolerance, LaunchBinding, NumericsMode, OpSpec, ParamSpec, ShapeDimExpr,
    SpecDType, ToleranceScale, ValueRange,
};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{AtomicOp, LinearExpr};

/// Outcome returned by [`check_numerics`], separating hard failures from fail-closed
/// inconclusive diagnostics (e.g. quantitative tolerance requiring `Domain::Functional`).
#[derive(Clone, Debug, Default)]
pub struct NumericsOutcome {
    pub failures: Vec<FailureDiagnostic>,
    pub inconclusives: Vec<FailureDiagnostic>,
}

/// Runs CFG fixed-point numerical safety, interval analysis, output finiteness certification,
/// and quantitative `ErrorTolerance` verification on the lowered kernel.
pub fn check_numerics(
    lowered: &LoweredKernel,
    spec: &OpSpec,
    launch: &LaunchBinding,
    verified_smem_regions: &BTreeSet<u32>,
    functional_ran: bool,
    verified_outputs: &BTreeMap<String, VerifiedOutputEquiv>,
) -> NumericsOutcome {
    check_numerics_with_tile_max(
        lowered,
        spec,
        launch,
        verified_smem_regions,
        functional_ran,
        verified_outputs,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check_numerics_with_tile_max(
    lowered: &LoweredKernel,
    spec: &OpSpec,
    launch: &LaunchBinding,
    verified_smem_regions: &BTreeSet<u32>,
    functional_ran: bool,
    verified_outputs: &BTreeMap<String, VerifiedOutputEquiv>,
    nonempty_tile_max: Option<u32>,
    graph: Option<&mut StageBounds>,
) -> NumericsOutcome {
    let mut failures = Vec::new();
    let mut inconclusives = Vec::new();
    let cfg = &lowered.cfg;
    if cfg.blocks.is_empty() {
        return NumericsOutcome {
            failures,
            inconclusives,
        };
    }

    let (inputs, mut stores) = match graph {
        Some(flow) => (flow.inputs.as_ref(), Some(&mut flow.stores)),
        None => (None, None),
    };
    let mut ctx = TransferCtx::new(lowered, spec, launch, verified_smem_regions, inputs);
    ctx.nonempty_tile_max = nonempty_tile_max;

    // Identify blocks inside any canonical non-spin loop (for 16-bit accumulator checks) and
    // top-level canonical natural loops (whose bodies are summarized by `loops::summarize_natural_loop`).
    let mut loop_body_blocks: BTreeSet<usize> = BTreeSet::new();
    let mut nested_loop_headers: BTreeSet<usize> = BTreeSet::new();
    for (&header, nodes) in &cfg.loops {
        if matches!(
            cfg.loop_shapes.get(&header),
            Some(CanonicalLoopShape::MbarrierSpin { .. })
        ) {
            continue;
        }
        loop_body_blocks.extend(nodes.iter().copied());
        for (&other_hdr, other_nodes) in &cfg.loops {
            if other_hdr != header && other_nodes.contains(&header) {
                nested_loop_headers.insert(header);
            }
        }
    }

    // Single flow-sensitive CFG fixed-point pass (carrying slice-aware `smem` inside `BlockState`).
    let (final_in_states, converged) = run_cfg_forward_pass(&ctx, &nested_loop_headers);

    if !converged {
        failures.push(FailureDiagnostic {
            domain: Domain::Numerics,
            code: "NumericsAnalysisUnconverged".to_string(),
            line: 0,
            message: "CFG numerical interval analysis exceeded iteration budget before reaching a fixed point".to_string(),
            witness: BTreeMap::new(),
        });
    }

    // Fail closed with `Inconclusive` if any output declares an `ErrorTolerance` while
    // `Domain::Functional` was skipped (`VerifyConfig::safety_only`).
    let mut reported_req_func: BTreeSet<String> = BTreeSet::new();
    if !functional_ran {
        for p in &spec.params {
            if let ParamSpec::Buffer {
                name,
                dtype,
                access,
                ..
            } = p
                && matches!(access, BufferAccess::Out | BufferAccess::InOut)
                && dtype.is_float_or_quant()
                && spec.effective_tolerance(name).is_some()
            {
                reported_req_func.insert(name.clone());
                inconclusives.push(FailureDiagnostic {
                    domain: Domain::Numerics,
                    code: "ToleranceRequiresFunctionalDomain".to_string(),
                    line: 1,
                    message: format!(
                        "output `{name}` declares quantitative ErrorTolerance against OpSpec.math, which requires `functional` domain verification"
                    ),
                    witness: BTreeMap::new(),
                });
            }
        }
    }

    // Final single diagnostic pass over converged block-entry states (including flow-sensitive `smem`).
    let require_f32_acc = spec.numerics.min_acc_dtype == SpecDType::F32;
    let exact_bitwise = spec.numerics.mode == NumericsMode::ExactBitwise;
    let basis = ctx.spec_basis.as_ref();

    for (bb_idx, bb) in cfg.blocks.iter().enumerate() {
        let Some(mut st) = final_in_states[bb_idx].clone() else {
            continue;
        };
        let in_loop = loop_body_blocks.contains(&bb_idx);

        for inst in bb.insts(&lowered.entry) {
            let op = inst.opcode.as_str();
            let src_line = lowered.origins.source_line(inst.site_id);
            let min_norm = min_pos_normal_for(inst);
            let ftz = inst.has_modifier("ftz");

            transfer::check_half_formats(
                inst,
                &st,
                &ctx,
                src_line,
                &mut failures,
                &mut inconclusives,
            );

            // 1. ExactBitwise mode forbids `.approx` instructions.
            if exact_bitwise && inst.modifiers.iter().any(|m| m == "approx") {
                failures.push(FailureDiagnostic {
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
                    failures.push(FailureDiagnostic {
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
                    failures.push(FailureDiagnostic {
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
            if require_f32_acc
                && op == "multimem"
                && (inst.has_modifier("ld_reduce") || inst.has_modifier("red"))
                && inst.has_modifier("add")
                && inst
                    .modifiers
                    .iter()
                    .any(|m| matches!(m.as_str(), "f16" | "f16x2" | "bf16" | "bf16x2"))
                && !inst.modifiers.iter().any(|m| m == "acc::f32")
            {
                failures.push(FailureDiagnostic {
                    domain: Domain::Numerics,
                    code: "LowPrecisionAccumulatorOverflow".to_string(),
                    line: src_line,
                    message: format!(
                        "multimem reduction `{}` uses 16-bit accumulation without `.acc::f32` under min_acc_dtype=f32",
                        inst.full_mnemonic()
                    ),
                    witness: BTreeMap::new(),
                });
            }

            // 3. Domain safety checks for `rsqrt`, `sqrt`, `rcp`, float `div`, `lg2`, `sin`/`cos`.
            if op == "rsqrt"
                && let Some(src) = inst.operands.get(1)
            {
                let b = eval_float_operand(src, inst_float_format(inst), &st, basis);
                if b.pos_lb(min_norm).is_none() {
                    failures.push(FailureDiagnostic {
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
                let b = eval_float_operand(src, inst_float_format(inst), &st, basis);
                if !b.non_neg() {
                    failures.push(FailureDiagnostic {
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
                let b = eval_float_operand(src, inst_float_format(inst), &st, basis);
                let min_nz = min_nonzero_for(inst);
                if b.pos_lb(min_nz).is_none() && !b.non_zero_finite(min_nz) {
                    failures.push(FailureDiagnostic {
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
                && is_float_inst(inst)
                && let Some(denom) = inst.operands.get(2)
            {
                let b = eval_float_operand(denom, inst_float_format(inst), &st, basis);
                let min_nz = min_nonzero_for(inst);
                if b.pos_lb(min_nz).is_none() && !b.non_zero_finite(min_nz) {
                    failures.push(FailureDiagnostic {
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
            if op == "lg2"
                && let Some(src) = inst.operands.get(1)
            {
                let b = eval_float_operand(src, inst_float_format(inst), &st, basis);
                let min_allowed = if ftz { min_norm } else { Dy::pow2(-149) };
                if b.pos_lb(min_allowed).is_none() {
                    failures.push(FailureDiagnostic {
                        domain: Domain::Numerics,
                        code: "UnguardedLogOperand".to_string(),
                        line: src_line,
                        message: format!(
                            "`{}` operand `{src}` is not provably strictly positive (> 0){}",
                            inst.full_mnemonic(),
                            if ftz { " above FTZ threshold" } else { "" }
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
            if matches!(op, "sin" | "cos")
                && let Some(src) = inst.operands.get(1)
            {
                let b = eval_float_operand(src, inst_float_format(inst), &st, basis);
                let intrinsic_hazard =
                    b.intrinsic_nan || b.intrinsic_pos_inf || b.intrinsic_neg_inf;
                let overflow_hazard = (b.overflow_nan || b.overflow_pos_inf || b.overflow_neg_inf)
                    && (spec.has_explicit_numerics_bounds() || b.unbounded_params.is_empty());
                if intrinsic_hazard || overflow_hazard {
                    failures.push(FailureDiagnostic {
                        domain: Domain::Numerics,
                        code: "UnguardedTrigOperand".to_string(),
                        line: src_line,
                        message: format!(
                            "`{}` operand `{src}` may be non-finite (NaN or +/-Inf){}",
                            inst.full_mnemonic(),
                            format_unbounded_hint(&b.unbounded_params)
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }

            // 4. Output finiteness & quantitative `ErrorTolerance` certification at global stores,
            //    global atomics, and TMA S2G stores.
            check_output_store(
                inst,
                bb_idx,
                src_line,
                &st,
                &ctx,
                functional_ran,
                verified_outputs,
                stores.as_deref_mut(),
                &mut reported_req_func,
                &mut failures,
                &mut inconclusives,
            );

            transfer_inst(inst, &mut st, &ctx);
        }
    }

    NumericsOutcome {
        failures,
        inconclusives,
    }
}

/// Computes Reverse Post-Order (RPO) ranks for `cfg` blocks from entry block `0`.
/// For every forward DAG edge `u -> v`, `rank[u] < rank[v]`, guaranteeing all forward
/// predecessors (such as single-thread TMA G2S branches) are processed before join points.
pub(super) fn compute_rpo_rank(cfg: &crate::ptx::cfg::Cfg) -> Vec<usize> {
    let n = cfg.blocks.len();
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    if n > 0 {
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        visited[0] = true;
        while let Some((bb, next_succ)) = stack.last_mut() {
            let succs = cfg.blocks[*bb].successors();
            if *next_succ < succs.len() {
                let s = succs[*next_succ];
                *next_succ += 1;
                if s < n && !visited[s] {
                    visited[s] = true;
                    stack.push((s, 0));
                }
            } else {
                postorder.push(*bb);
                stack.pop();
            }
        }
    }
    let mut rank = vec![n; n];
    let len = postorder.len();
    for (i, &bb) in postorder.iter().enumerate() {
        rank[bb] = len - 1 - i;
    }
    rank
}

const MAX_POWERSET_DISJUNCTS: usize = 4;

fn fold_disjuncts(disjuncts: &[BlockState]) -> Option<BlockState> {
    let mut acc = disjuncts.first()?.clone();
    for st in &disjuncts[1..] {
        acc = BlockState::join(&acc, st);
    }
    Some(acc)
}

fn propagate_disjunct_edge(
    succ: usize,
    incoming: BlockState,
    is_back: bool,
    rpo_rank: &[usize],
    in_disjuncts: &mut [Vec<BlockState>],
    worklist: &mut BTreeSet<(usize, usize)>,
) {
    let slot = &mut in_disjuncts[succ];
    let changed = if slot.is_empty() {
        slot.push(incoming);
        true
    } else if is_back {
        let prev = fold_disjuncts(slot).unwrap_or_default();
        let next = BlockState::widen_loop(&prev, &incoming);
        if slot.len() == 1 && slot[0] == next {
            false
        } else {
            slot.clear();
            slot.push(next);
            true
        }
    } else if slot.iter().any(|s| s == &incoming) {
        false
    } else if slot.len() < MAX_POWERSET_DISJUNCTS {
        slot.push(incoming);
        true
    } else {
        // Merge into an existing slot sharing the same `int_ranges` shape if possible, else last slot.
        let merge_idx = slot
            .iter()
            .position(|s| s.int_ranges == incoming.int_ranges)
            .unwrap_or(slot.len() - 1);
        let merged = BlockState::join(&slot[merge_idx], &incoming);
        if merged != slot[merge_idx] {
            slot[merge_idx] = merged;
            true
        } else {
            false
        }
    };
    if changed {
        worklist.insert((rpo_rank[succ], succ));
    }
}

fn run_cfg_forward_pass(
    ctx: &TransferCtx<'_>,
    nested_loop_headers: &BTreeSet<usize>,
) -> (Vec<Option<BlockState>>, bool) {
    let cfg = &ctx.lowered.cfg;
    let n = cfg.blocks.len();
    let rpo_rank = compute_rpo_rank(cfg);
    let mut in_disjuncts: Vec<Vec<BlockState>> = vec![Vec::new(); n];
    let mut pre_header_states: BTreeMap<usize, BlockState> = BTreeMap::new();
    in_disjuncts[0].push(BlockState::default());

    let mut worklist: BTreeSet<(usize, usize)> = BTreeSet::new();
    worklist.insert((rpo_rank[0], 0));
    let mut published_tma_smem = ctx.published_tma_smem.clone();
    let mut mbarrier_spin_bbs: BTreeSet<usize> = BTreeSet::new();
    let mut visited_iters = 0usize;
    let max_iters = n.saturating_mul(64).saturating_add(256);
    let mut converged = true;

    while let Some((_, bb_idx)) = worklist.pop_first() {
        visited_iters += 1;
        if visited_iters > max_iters {
            converged = false;
            break;
        }
        if in_disjuncts[bb_idx].is_empty() {
            continue;
        }

        // Top-level canonical loop handling (folds incoming disjuncts at loop entry).
        if !nested_loop_headers.contains(&bb_idx)
            && let Some(loop_nodes) = cfg.loops.get(&bb_idx)
        {
            match cfg.loop_shapes.get(&bb_idx) {
                Some(CanonicalLoopShape::MbarrierSpin { exit_bb, .. }) => {
                    mbarrier_spin_bbs.insert(bb_idx);
                    let Some(mut st) = fold_disjuncts(&in_disjuncts[bb_idx]) else {
                        continue;
                    };
                    eval_block_and_term_taint(bb_idx, &mut st, ctx);
                    if !published_tma_smem.regions.is_empty() {
                        st.smem = SmemSummary::join(&st.smem, &published_tma_smem);
                    }
                    propagate_disjunct_edge(
                        *exit_bb,
                        st,
                        false,
                        &rpo_rank,
                        &mut in_disjuncts,
                        &mut worklist,
                    );
                    continue;
                }
                Some(CanonicalLoopShape::FlagAcquireSpin { exit_bb, .. }) => {
                    mbarrier_spin_bbs.insert(bb_idx);
                    let Some(mut st) = fold_disjuncts(&in_disjuncts[bb_idx]) else {
                        continue;
                    };
                    eval_block_and_term_taint(bb_idx, &mut st, ctx);
                    propagate_disjunct_edge(
                        *exit_bb,
                        st,
                        false,
                        &rpo_rank,
                        &mut in_disjuncts,
                        &mut worklist,
                    );
                    continue;
                }
                Some(
                    CanonicalLoopShape::PreTested { exit_bb }
                    | CanonicalLoopShape::BottomTested { exit_bb, .. },
                ) => {
                    let pre = pre_header_states
                        .get(&bb_idx)
                        .cloned()
                        .or_else(|| fold_disjuncts(&in_disjuncts[bb_idx]))
                        .unwrap_or_default();
                    let summary = summarize_natural_loop(bb_idx, loop_nodes, &pre, ctx);
                    converged &= summary.converged;
                    for (inner_bb, inner_st) in summary.inner_states {
                        let merged = match fold_disjuncts(&in_disjuncts[inner_bb]) {
                            Some(prev) => BlockState::join(&prev, &inner_st),
                            None => inner_st,
                        };
                        in_disjuncts[inner_bb] = vec![merged];
                    }
                    if let Some(ex_st) = summary.exit_state {
                        propagate_disjunct_edge(
                            *exit_bb,
                            ex_st,
                            false,
                            &rpo_rank,
                            &mut in_disjuncts,
                            &mut worklist,
                        );
                    }
                    continue;
                }
                None => {}
            }
        }

        let has_tma_load = cfg.blocks[bb_idx]
            .insts(&ctx.lowered.entry)
            .into_iter()
            .any(|inst| {
                ctx.lowered
                    .sites
                    .tma_sites
                    .get(&inst.site_id)
                    .is_some_and(|t| !t.is_store)
            });

        let cur_disjuncts = in_disjuncts[bb_idx].clone();
        for mut st in cur_disjuncts {
            eval_block_and_term_taint(bb_idx, &mut st, ctx);
            if has_tma_load {
                let next_pub = SmemSummary::join(&published_tma_smem, &st.smem);
                if next_pub != published_tma_smem {
                    published_tma_smem = next_pub;
                    for &mb_bb in &mbarrier_spin_bbs {
                        if !in_disjuncts[mb_bb].is_empty() {
                            worklist.insert((rpo_rank[mb_bb], mb_bb));
                        }
                    }
                }
            }

            let out_edges: Vec<(usize, BlockState)> = match &cfg.blocks[bb_idx].term {
                Terminator::CondBranch {
                    guard,
                    target,
                    fallthrough,
                    ..
                } if target != fallthrough => {
                    let mut edges = Vec::with_capacity(2);
                    if let Some(t_st) = refine_state_for_branch(&st, guard, true) {
                        edges.push((*target, t_st));
                    }
                    if let Some(f_st) = refine_state_for_branch(&st, guard, false) {
                        edges.push((*fallthrough, f_st));
                    }
                    edges
                }
                _ => cfg.blocks[bb_idx]
                    .successors()
                    .into_iter()
                    .map(|s| (s, st.clone()))
                    .collect(),
            };

            for (succ, edge_st) in out_edges {
                let is_back = cfg.back_edges.contains(&(bb_idx, succ));
                let succ_is_top_loop = !nested_loop_headers.contains(&succ)
                    && cfg.loops.contains_key(&succ)
                    && matches!(
                        cfg.loop_shapes.get(&succ),
                        Some(
                            CanonicalLoopShape::PreTested { .. }
                                | CanonicalLoopShape::BottomTested { .. }
                        )
                    );
                if succ_is_top_loop && !is_back {
                    let changed = match pre_header_states.get(&succ) {
                        None => {
                            pre_header_states.insert(succ, edge_st.clone());
                            true
                        }
                        Some(prev) => {
                            let next = BlockState::join(prev, &edge_st);
                            if &next != prev {
                                pre_header_states.insert(succ, next);
                                true
                            } else {
                                false
                            }
                        }
                    };
                    if in_disjuncts[succ].is_empty() {
                        in_disjuncts[succ].push(edge_st);
                    }
                    if changed {
                        worklist.insert((rpo_rank[succ], succ));
                    }
                    continue;
                }
                propagate_disjunct_edge(
                    succ,
                    edge_st,
                    is_back,
                    &rpo_rank,
                    &mut in_disjuncts,
                    &mut worklist,
                );
            }
        }
    }

    let in_states = in_disjuncts.iter().map(|ds| fold_disjuncts(ds)).collect();
    (in_states, converged)
}

/// Evaluates every instruction in `bb_idx` and taints `st.inexact_control` if the block's
/// terminator branches on an inexact floating-point predicate with distinct targets.
fn eval_block_and_term_taint(bb_idx: usize, st: &mut BlockState, ctx: &TransferCtx<'_>) {
    eval_block_insts(bb_idx, st, ctx);
    if block_ends_with_inexact_branch(bb_idx, st, ctx) {
        st.taint_inexact_control();
    }
}

fn block_ends_with_inexact_branch(bb_idx: usize, st: &BlockState, ctx: &TransferCtx<'_>) -> bool {
    matches!(
        &ctx.lowered.cfg.blocks[bb_idx].term,
        Terminator::CondBranch {
            guard,
            target,
            fallthrough,
            ..
        } if target != fallthrough && st.inexact_preds.contains(&guard.pred_reg)
    )
}

#[allow(clippy::too_many_arguments)]
fn check_output_store(
    inst: &PtxInst,
    bb_idx: usize,
    src_line: u32,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
    functional_ran: bool,
    verified_outputs: &BTreeMap<String, VerifiedOutputEquiv>,
    stores: Option<&mut graph::Stores>,
    reported_req_func: &mut BTreeSet<String>,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) {
    let lowered = ctx.lowered;
    let basis = ctx.spec_basis.as_ref();
    let inexact_cf = st.inexact_control
        || inst
            .guard
            .as_ref()
            .is_some_and(|g| st.inexact_preds.contains(&g.pred_reg));

    // (a) `st.global` or `multimem.st`
    if (inst.opcode == "st" || (inst.opcode == "multimem" && inst.has_modifier("st")))
        && let Some(site) = lowered.sites.global_sites.get(&inst.site_id)
        && site.is_store
    {
        let Some((dst_dtype, _, _)) = writable_float_buffer(ctx.spec, &site.buf_name) else {
            return;
        };
        let mut stored = extract_global_store_value(inst, dst_dtype, st, basis);
        if inexact_cf {
            stored.err = None;
        }
        if let Some(stores) = stores {
            stores.record(
                &site.buf_name,
                &stored,
                verified_outputs.get(&site.buf_name),
            );
        }
        if ctx.spec.numerics.require_finite {
            verify_stored_value(
                &site.buf_name,
                dst_dtype,
                &stored,
                inst,
                src_line,
                ctx.spec,
                failures,
            );
        }
        // A replayed input carries upstream error relative to the model.
        // Local tolerances apply only to the independent kernel proof.
        if ctx.inputs.is_none()
            && let Some(tol) = ctx.spec.effective_tolerance(&site.buf_name)
        {
            verify_stored_tolerance(
                &site.buf_name,
                &stored,
                inexact_cf,
                tol,
                inst,
                src_line,
                ctx.spec,
                functional_ran,
                verified_outputs.get(&site.buf_name),
                reported_req_func,
                failures,
                inconclusives,
            );
        }
        return;
    }

    // A partial set of stores cannot certify a graph output.
    if let Some(stores) = stores
        && (lowered
            .sites
            .atomic_sites
            .get(&inst.site_id)
            .is_some_and(|s| s.is_global)
            || lowered
                .sites
                .tma_sites
                .get(&inst.site_id)
                .is_some_and(|s| s.is_store))
    {
        stores.unsupported = true;
    }

    // (b) `atom.global` / `red.global`
    if let Some(site) = lowered.sites.atomic_sites.get(&inst.site_id)
        && site.is_global
        && let Some(buf_name) = &site.buf_name
    {
        let Some((dst_dtype, access, vr)) = writable_float_buffer(ctx.spec, buf_name) else {
            return;
        };
        let val_op = if site.is_reduction {
            inst.operands.get(1)
        } else {
            inst.operands.get(2)
        };
        let val_est = match (val_op, FloatFormat::from_spec_dtype(dst_dtype)) {
            (Some(o), Some(dst_fmt)) if ptx_float_mod_matches_dtype(inst, dst_dtype) => {
                eval_float_operand(o, dst_fmt, st, basis)
            }
            _ => FloatInterval::unknown(),
        };
        let mut final_est =
            eval_atomic_output_est(site, buf_name, dst_dtype, access, vr, &val_est, bb_idx, ctx);
        if inexact_cf {
            final_est.err = None;
        }
        if ctx.spec.numerics.require_finite {
            verify_stored_value(
                buf_name, dst_dtype, &final_est, inst, src_line, ctx.spec, failures,
            );
        }
        if let Some(tol) = ctx.spec.effective_tolerance(buf_name) {
            verify_stored_tolerance(
                buf_name,
                &final_est,
                inexact_cf,
                tol,
                inst,
                src_line,
                ctx.spec,
                functional_ran,
                verified_outputs.get(buf_name),
                reported_req_func,
                failures,
                inconclusives,
            );
        }
        return;
    }

    // (c) TMA S2G (`cp.async.bulk.tensor...global.shared::cta`)
    if let Some(tma) = lowered.sites.tma_sites.get(&inst.site_id)
        && tma.is_store
    {
        let Some((dst_dtype, _, _)) = writable_float_buffer(ctx.spec, &tma.buf_name) else {
            return;
        };
        let span = smem_span_from_offset(
            &tma.smem_byte_offset,
            tma.tile_bytes,
            &ctx.lowered.var_table,
        );
        let mut stored =
            match st
                .smem
                .read_verified(tma.smem_region_id, span, ctx.verified_smem_regions)
            {
                Some((dt, val)) if dt == dst_dtype => val,
                _ => FloatInterval::unknown(),
            };
        if inexact_cf {
            stored.err = None;
        }
        if ctx.spec.numerics.require_finite {
            verify_stored_value(
                &tma.buf_name,
                dst_dtype,
                &stored,
                inst,
                src_line,
                ctx.spec,
                failures,
            );
        }
        if let Some(tol) = ctx.spec.effective_tolerance(&tma.buf_name) {
            verify_stored_tolerance(
                &tma.buf_name,
                &stored,
                inexact_cf,
                tol,
                inst,
                src_line,
                ctx.spec,
                functional_ran,
                verified_outputs.get(&tma.buf_name),
                reported_req_func,
                failures,
                inconclusives,
            );
        }
    }
}

fn writable_float_buffer(
    spec: &OpSpec,
    buf_name: &str,
) -> Option<(SpecDType, BufferAccess, Option<ValueRange>)> {
    spec.params.iter().find_map(|p| match p {
        ParamSpec::Buffer {
            name,
            dtype,
            access,
            value_range,
            ..
        } if name == buf_name
            && matches!(access, BufferAccess::Out | BufferAccess::InOut)
            && dtype.is_float_or_quant() =>
        {
            Some((*dtype, *access, *value_range))
        }
        _ => None,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_atomic_output_est(
    site: &AtomicSiteMeta,
    buf_name: &str,
    dst_dtype: SpecDType,
    access: BufferAccess,
    vr: Option<ValueRange>,
    val_est: &FloatInterval,
    bb_idx: usize,
    ctx: &TransferCtx<'_>,
) -> FloatInterval {
    // A read-modify-write atomic on an uninitialized `Out` buffer observes arbitrary initial bits.
    let init = if access == BufferAccess::InOut {
        spec_float_param_est(
            buf_name,
            dst_dtype,
            vr,
            false,
            ctx.spec.numerics.require_finite,
        )
    } else {
        FloatInterval::unknown()
    };
    let Some(dst_fmt) = FloatFormat::from_spec_dtype(dst_dtype) else {
        return FloatInterval::unknown();
    };

    match site.op {
        AtomicOp::Min | AtomicOp::Max => {
            let stepped = eval_minmax_est(
                &init,
                val_est,
                site.op == AtomicOp::Max,
                false,
                dst_fmt,
                false,
            );
            FloatInterval::join(&init, &stepped)
        }
        AtomicOp::Add => {
            let mult = max_atomic_writer_multiplicity(site, buf_name, bb_idx, ctx);
            let mut out = FloatInterval {
                finite_range: None,
                intrinsic_pos_inf: init.intrinsic_pos_inf || val_est.intrinsic_pos_inf,
                intrinsic_neg_inf: init.intrinsic_neg_inf || val_est.intrinsic_neg_inf,
                overflow_pos_inf: init.overflow_pos_inf || val_est.overflow_pos_inf,
                overflow_neg_inf: init.overflow_neg_inf || val_est.overflow_neg_inf,
                intrinsic_nan: init.intrinsic_nan || val_est.intrinsic_nan,
                overflow_nan: init.overflow_nan || val_est.overflow_nan,
                unbounded_params: init
                    .unbounded_params
                    .union(&val_est.unbounded_params)
                    .cloned()
                    .collect(),
                is_neg_sentinel: false,
                ex2_pos_inf_min_ideal_exp: None,
                err: None,
            };
            let multi_writer = mult.is_none_or(|m| m >= 2);
            if (init.intrinsic_pos_inf && val_est.intrinsic_neg_inf)
                || (init.intrinsic_neg_inf && val_est.intrinsic_pos_inf)
                || (multi_writer && val_est.intrinsic_pos_inf && val_est.intrinsic_neg_inf)
            {
                out.intrinsic_nan = true;
            } else if (init.may_pos_inf() && val_est.may_neg_inf())
                || (init.may_neg_inf() && val_est.may_pos_inf())
                || (multi_writer && val_est.may_pos_inf() && val_est.may_neg_inf())
            {
                out.mark_overflow_nan();
            }

            let (Some(m), Some((i_lo, i_hi)), Some((v_lo, v_hi))) =
                (mult, init.finite_range, val_est.finite_range)
            else {
                // Unbounded concurrent writer count: non-zero atomic additions can overflow.
                if val_est
                    .finite_range
                    .is_some_and(|(lo, hi)| lo < Dy::ZERO || hi > Dy::ZERO)
                {
                    if val_est.finite_range.is_some_and(|(_, hi)| hi > Dy::ZERO) {
                        out.mark_overflow_pos_inf();
                    }
                    if val_est.finite_range.is_some_and(|(lo, _)| lo < Dy::ZERO) {
                        out.mark_overflow_neg_inf();
                    }
                    if out.intrinsic_pos_inf && out.intrinsic_neg_inf {
                        out.intrinsic_nan = true;
                    } else if out.may_pos_inf() && out.may_neg_inf() {
                        out.mark_overflow_nan();
                    }
                } else {
                    out.finite_range = init.finite_range;
                }
                out.enforce_invariants();
                return out;
            };
            let d_mag = range_abs_max(v_lo, v_hi);
            let i_mag = range_abs_max(i_lo, i_hi);
            let (u_rn, eta_rn) = dst_fmt.round_error_rn();
            let d_eff = d_mag.add_up(eta_rn);
            let m_dy = Dy::normalize(i128::from(m), 0);
            let lin_mag = i_mag.add_up(Dy::from_int(2).mul_up(m_dy).mul_up(d_eff));
            let mag = if m <= 1_000_000 {
                let geom = i_mag
                    .add_up(m_dy.mul_up(d_eff))
                    .mul_up(Dy::ONE.add_up(u_rn).pow_up(m));
                geom.min(lin_mag)
            } else {
                lin_mag
            };
            let lo = if i_lo >= Dy::ZERO && v_lo >= Dy::ZERO {
                i_lo
            } else {
                mag.neg()
            };
            let hi = if i_hi <= Dy::ZERO && v_hi <= Dy::ZERO {
                i_hi
            } else {
                mag
            };
            out.finite_range = Some((lo.cap_down(MAX_MANTISSA_BITS), hi.cap_up(MAX_MANTISSA_BITS)));
            let mut clamped = out.clamp_to_format_overflow(dst_fmt, FloatRoundMode::Rn, false);
            if clamped.is_strictly_finite()
                && let (Some(ie), Some(ve)) = (init.err, val_est.err)
            {
                let g_m = Dy::ONE.add_up(u_rn).pow_up(m);
                let r_mag = g_m.mul_up(Dy::ONE.add_up(ve.mag_rel)).sub_up(Dy::ONE);
                let a_mag = g_m.mul_up(ie.mag_abs.add_up(m_dy.mul_up(ve.mag_abs.add_up(eta_rn))));
                let ideal_lo = ie
                    .ideal_lo
                    .add_down(m_dy.mul_down(ve.ideal_lo.min(Dy::ZERO)));
                let ideal_hi = ie.ideal_hi.add_up(m_dy.mul_up(ve.ideal_hi.max(Dy::ZERO)));
                let mag_lo = ie.mag_lo;
                let mag_hi = ie.mag_hi.add_up(m_dy.mul_up(ve.mag_hi));
                let max_abs_err = g_m
                    .sub_up(Dy::ONE)
                    .mul_up(ie.mag_hi)
                    .add_up(r_mag.mul_up(m_dy.mul_up(ve.mag_hi)))
                    .add_up(a_mag);
                let same_sign = ie.is_cancellation_free_sign_definite()
                    && ve.is_cancellation_free_sign_definite()
                    && ((ie.ideal_lo >= Dy::ZERO && ve.ideal_lo >= Dy::ZERO)
                        || (ie.ideal_hi <= Dy::ZERO && ve.ideal_hi <= Dy::ZERO));
                let (exact_rel, exact_abs) = if same_sign {
                    (r_mag, a_mag)
                } else {
                    (Dy::ZERO, max_abs_err)
                };
                clamped.err = Some(
                    error::ErrorEnvelope {
                        ideal_lo,
                        ideal_hi,
                        mag_lo,
                        mag_hi,
                        exact_rel,
                        exact_abs,
                        mag_rel: r_mag,
                        mag_abs: a_mag,
                        max_abs_err,
                    }
                    .tighten(),
                );
            }
            clamped
        }
        _ => FloatInterval::unknown(),
    }
}

/// Computes a sound upper bound on the total number of atomic updates targeting the same element of
/// `buf_name` across unpartitioned launch axes, enclosing loop trips, and all global atomic sites
/// targeting `buf_name`. Returns `None` if any unpartitioned axis or enclosing loop is unbounded.
fn max_atomic_writer_multiplicity(
    site: &AtomicSiteMeta,
    buf_name: &str,
    bb_idx: usize,
    ctx: &TransferCtx<'_>,
) -> Option<u64> {
    let mut coord_caps: BTreeMap<&str, Option<u128>> = BTreeMap::new();
    for (axis, name) in [(0, "ctaid.x"), (1, "ctaid.y"), (2, "ctaid.z")] {
        let hi = ShapeDimExpr::parse(&ctx.launch.grid[axis])
            .ok()
            .and_then(|e| e.value_bounds(&ctx.spec.dims).1);
        coord_caps.insert(name, hi);
    }
    coord_caps.insert("tid.x", Some(u128::from(ctx.launch.block[0].max(1))));
    coord_caps.insert("tid.y", Some(u128::from(ctx.launch.block[1].max(1))));
    coord_caps.insert("tid.z", Some(u128::from(ctx.launch.block[2].max(1))));

    // Identify launch coordinate dimensions that uniquely partition `(row, col)` without aliasing.
    let row_info = site
        .row
        .as_ref()
        .map(|e| collect_non_aliasing_coords(e, &ctx.lowered.var_table));
    let col_info = site
        .col
        .as_ref()
        .map(|e| collect_non_aliasing_coords(e, &ctx.lowered.var_table));
    let partitioned: BTreeSet<String> = match (row_info, col_info) {
        (Some((r_coords, r_vars)), Some((c_coords, c_vars))) => {
            if r_vars.is_disjoint(&c_vars) {
                r_coords.union(&c_coords).cloned().collect()
            } else {
                let rem_r = remaining_grid_multiplicity(&coord_caps, &r_coords);
                let rem_c = remaining_grid_multiplicity(&coord_caps, &c_coords);
                match (rem_r, rem_c) {
                    (Some(a), Some(b)) => {
                        if a <= b {
                            r_coords
                        } else {
                            c_coords
                        }
                    }
                    (Some(_), None) => r_coords,
                    (None, Some(_)) => c_coords,
                    (None, None) => {
                        if eliminated_finite_product(&coord_caps, &r_coords)
                            >= eliminated_finite_product(&coord_caps, &c_coords)
                        {
                            r_coords
                        } else {
                            c_coords
                        }
                    }
                }
            }
        }
        (Some((r_coords, _)), None) => r_coords,
        (None, Some((c_coords, _))) => c_coords,
        (None, None) => BTreeSet::new(),
    };

    let mut mult = remaining_grid_multiplicity(&coord_caps, &partitioned)?;

    // Multiply by the product of `max_trips` across every enclosing non-spin loop.
    for (&hdr, nodes) in &ctx.lowered.cfg.loops {
        if !nodes.contains(&bb_idx) {
            continue;
        }
        if matches!(
            ctx.lowered.cfg.loop_shapes.get(&hdr),
            Some(CanonicalLoopShape::MbarrierSpin { .. })
        ) {
            continue;
        }
        let meta = ctx.lowered.sites.loop_headers.get(&hdr);
        let trips = extract_loop_trip_bounds(
            hdr,
            &ctx.lowered.cfg,
            meta,
            &ctx.lowered.var_table,
            &ctx.lowered.sites.clamp_raw_lower,
        );
        let max_t = trips.max_trips?;
        mult = mult.checked_mul(u128::from(max_t.max(1)))?;
    }

    // Multiply by total number of global atomic sites targeting `buf_name`.
    let site_count = ctx
        .lowered
        .sites
        .atomic_sites
        .values()
        .filter(|a| a.is_global && a.buf_name.as_deref() == Some(buf_name))
        .count();
    mult = mult.checked_mul(u128::try_from(site_count.max(1)).ok()?)?;

    u64::try_from(mult).ok()
}

fn remaining_grid_multiplicity(
    coord_caps: &BTreeMap<&str, Option<u128>>,
    partitioned: &BTreeSet<String>,
) -> Option<u128> {
    let mut mult: u128 = 1;
    for (&coord_name, &cap_opt) in coord_caps {
        if partitioned.contains(coord_name) {
            continue;
        }
        let cap = cap_opt?;
        mult = mult.checked_mul(cap.max(1))?;
    }
    Some(mult)
}

fn eliminated_finite_product(
    coord_caps: &BTreeMap<&str, Option<u128>>,
    partitioned: &BTreeSet<String>,
) -> u128 {
    let mut prod: u128 = 1;
    for (&coord_name, &cap_opt) in coord_caps {
        if partitioned.contains(coord_name)
            && let Some(cap) = cap_opt
        {
            prod = prod.saturating_mul(cap.max(1));
        }
    }
    prod
}

/// Conservatively identifies launch coordinate variables (`ctaid.*`, `tid.*`) that appear in a
/// strict radix decomposition inside `expr` so distinct coordinate values cannot collide,
/// returning `(partitioned_coords, referenced_vars)`.
fn collect_non_aliasing_coords(
    expr: &LinearExpr,
    vars: &VarTable,
) -> (BTreeSet<String>, BTreeSet<u32>) {
    // Merge duplicate `var_id` terms first by summing their coefficients.
    let mut merged: BTreeMap<u32, i128> = BTreeMap::new();
    for t in &expr.terms {
        let entry = merged.entry(t.var_id).or_insert(0);
        *entry = entry.saturating_add(i128::from(t.coeff));
    }
    let referenced_vars: BTreeSet<u32> = merged
        .iter()
        .filter_map(|(&vid, &c)| (c != 0).then_some(vid))
        .collect();

    let mut out = BTreeSet::new();
    let mut terms: Vec<(i128, String, i128)> = Vec::new();
    let mut non_coord_span: i128 = 0;

    for (&var_id, &coeff) in &merged {
        if coeff == 0 {
            continue;
        }
        let Some(info) = vars.get(var_id) else {
            return (BTreeSet::new(), referenced_vars);
        };
        let (Some(lo), Some(hi)) = (info.min_val, info.max_val) else {
            return (BTreeSet::new(), referenced_vars);
        };
        let span = i128::from(hi).saturating_sub(i128::from(lo));
        if matches!(
            info.name.as_str(),
            "ctaid.x" | "ctaid.y" | "ctaid.z" | "tid.x" | "tid.y" | "tid.z"
        ) && coeff > 0
        {
            terms.push((coeff, info.name.clone(), span));
        } else {
            non_coord_span = non_coord_span.saturating_add(coeff.abs().saturating_mul(span));
        }
    }

    terms.sort_by_key(|(stride, _, _)| *stride);
    let mut lower_max = non_coord_span;
    for (stride, name, span) in terms {
        if stride > lower_max {
            out.insert(name);
        }
        lower_max = lower_max.saturating_add(stride.saturating_mul(span));
    }
    (out, referenced_vars)
}

fn verify_stored_value(
    buf_name: &str,
    dst_dtype: SpecDType,
    stored: &FloatInterval,
    inst: &PtxInst,
    src_line: u32,
    spec: &OpSpec,
    diags: &mut Vec<FailureDiagnostic>,
) {
    let Some(dst_fmt) = FloatFormat::from_spec_dtype(dst_dtype) else {
        return;
    };
    let max_f = dst_fmt.max_finite();
    let min_f = if dst_fmt == FloatFormat::Ue8m0 {
        Dy::pow2(-127)
    } else if dst_fmt.spec().unsigned {
        Dy::ZERO
    } else {
        max_f.neg()
    };
    let out_of_range = stored
        .finite_range
        .is_some_and(|(lo, hi)| lo < min_f || hi > max_f);

    let intrinsic_hazard =
        stored.intrinsic_nan || stored.intrinsic_pos_inf || stored.intrinsic_neg_inf;
    let overflow_hazard =
        stored.overflow_nan || stored.overflow_pos_inf || stored.overflow_neg_inf || out_of_range;

    let must_reject = intrinsic_hazard
        || (overflow_hazard
            && (spec.has_explicit_numerics_bounds() || stored.unbounded_params.is_empty()));
    if !must_reject {
        return;
    }

    let mut hazards = Vec::new();
    if stored.may_be_nan() {
        hazards.push("NaN");
    }
    if stored.may_pos_inf() {
        hazards.push("+Inf");
    }
    if stored.may_neg_inf() {
        hazards.push("-Inf");
    }
    if out_of_range {
        hazards.push("exceeds target dtype finite limit");
    }
    let range_desc = match stored.finite_range {
        Some((lo, hi)) => format!("[{:.4e}, {:.4e}]", lo.to_f64_down(), hi.to_f64_up()),
        None => "empty finite range".to_string(),
    };
    let unbounded_hint = format_unbounded_hint(&stored.unbounded_params);
    diags.push(FailureDiagnostic {
        domain: Domain::Numerics,
        code: "NonFiniteOutputStore".to_string(),
        line: src_line,
        message: format!(
            "output store `{}` to `{buf_name}` ({dst_dtype:?}, limit [{:.4e}, {:.4e}]) may write {} (finite envelope {range_desc}){unbounded_hint}",
            inst.full_mnemonic(),
            min_f.to_f64_down(),
            max_f.to_f64_up(),
            hazards.join("/"),
        ),
        witness: BTreeMap::new(),
    });
}

fn output_envelope(
    stored: &FloatInterval,
    mode: NumericsMode,
    root_cast: Option<SpecDType>,
) -> Option<error::ErrorEnvelope> {
    let env = stored.is_strictly_finite().then_some(stored.err)??;
    if mode == NumericsMode::ExactAlgebraic
        && let Some(dt) = root_cast
    {
        let (u, eta) = FloatFormat::from_spec_dtype(dt)?.round_error_rn();
        env.against_rounded_spec(u, eta)
    } else {
        Some(env)
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_stored_tolerance(
    buf_name: &str,
    stored: &FloatInterval,
    inexact_cf: bool,
    tol: ErrorTolerance,
    inst: &PtxInst,
    src_line: u32,
    spec: &OpSpec,
    functional_ran: bool,
    verified_equiv: Option<&VerifiedOutputEquiv>,
    reported_req_func: &mut BTreeSet<String>,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) {
    if !functional_ran {
        if reported_req_func.insert(buf_name.to_string()) {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Numerics,
                code: "ToleranceRequiresFunctionalDomain".to_string(),
                line: src_line,
                message: format!(
                    "output `{buf_name}` declares quantitative ErrorTolerance against OpSpec.math, which requires `functional` domain verification"
                ),
                witness: BTreeMap::new(),
            });
        }
        return;
    }

    if spec.numerics.mode == NumericsMode::ExactAlgebraic
        && verified_equiv.is_some_and(|v| v.discontinuous_spec)
    {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Numerics,
            code: "ToleranceUnsupportedDiscontinuousSpec".to_string(),
            line: src_line,
            message: format!(
                "output `{buf_name}` depends on a discontinuous OpSpec.math primitive under ExactAlgebraic; quantitative tolerance cannot be certified statically"
            ),
            witness: BTreeMap::new(),
        });
        return;
    }

    let value_proved = verified_equiv.is_some_and(|v| v.value_proved);
    if !value_proved {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Numerics,
            code: "ToleranceUnverifiedDueToFunctional".to_string(),
            line: src_line,
            message: format!(
                "output `{buf_name}` cannot certify quantitative ErrorTolerance because OpSpec.math functional equivalence was not proved"
            ),
            witness: BTreeMap::new(),
        });
        return;
    }

    let eff_env = output_envelope(
        stored,
        spec.numerics.mode,
        verified_equiv.and_then(|v| v.root_cast_dtype),
    );
    let mag_non_inflated = verified_equiv.is_some_and(|v| v.magnitude_non_inflated);
    let allow_magnitude = tol.scale == ToleranceScale::Magnitude
        && (spec.numerics.mode == NumericsMode::ExactBitwise || mag_non_inflated);

    let Some(env) = eff_env else {
        let cf_hint = if inexact_cf {
            "; control flow or store guard depends on an inexact floating-point predicate"
        } else {
            ""
        };
        failures.push(FailureDiagnostic {
            domain: Domain::Numerics,
            code: "ErrorToleranceExceeded".to_string(),
            line: src_line,
            message: format!(
                "output store `{}` to `{buf_name}` lacks a finite bounded error envelope to certify {:?} tolerance (abs_tol={:.3e}, rel_tol={:.3e}){}{cf_hint}",
                inst.full_mnemonic(),
                tol.scale,
                tol.abs_tol,
                tol.rel_tol,
                format_unbounded_hint(&stored.unbounded_params),
            ),
            witness: BTreeMap::new(),
        });
        return;
    };

    if !certify_error_tolerance(env, tol, allow_magnitude) {
        let inflation_hint = if tol.scale == ToleranceScale::Magnitude && !mag_non_inflated {
            "; PTX computation inflates cancellation magnitude relative to OpSpec.math (only Exact envelope allowed)"
        } else {
            ""
        };
        failures.push(FailureDiagnostic {
            domain: Domain::Numerics,
            code: "ErrorToleranceExceeded".to_string(),
            line: src_line,
            message: format!(
                "output store `{}` to `{buf_name}` exceeds {:?} tolerance (abs_tol={:.3e}, rel_tol={:.3e}): derived exact=({:.3e}*|y|+{:.3e}), mag=({:.3e}*M+{:.3e}), max_abs={:.3e}{inflation_hint}",
                inst.full_mnemonic(),
                tol.scale,
                tol.abs_tol,
                tol.rel_tol,
                env.exact_rel.to_f64_up(),
                env.exact_abs.to_f64_up(),
                env.mag_rel.to_f64_up(),
                env.mag_abs.to_f64_up(),
                env.max_abs_err.to_f64_up(),
            ),
            witness: BTreeMap::new(),
        });
    }
}

fn format_unbounded_hint(unbounded: &BTreeSet<String>) -> String {
    if unbounded.is_empty() {
        String::new()
    } else {
        let names: Vec<&str> = unbounded.iter().map(String::as_str).collect();
        format!("; missing value_range on input(s): {}", names.join(", "))
    }
}
