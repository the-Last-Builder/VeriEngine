//! Symbolic-agreement, backedge, and branch-control proof helpers for `PipelinePlan`.
use super::plan::*;
use super::ring_layout::*;
use super::sym_step::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::dot_error::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::guards;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

// ============================================================================
// Proof Helpers Shared by `cta_wgmma` and `cta_mma`
// ============================================================================
pub proof fn lemma_sym_subsumes_agrees(
    strong: SymRegFile,
    weak: SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
)
    requires
        sym_subsumes(strong, weak),
        strong.agrees(s, l, inp, place, ctx, ec, th, iv),
    ensures
        weak.agrees(s, l, inp, place, ctx, ec, th, iv),
{
    reveal(sym_subsumes);
    reveal(SymRegFile::agrees);
}

pub proof fn lemma_sym_entry_agrees(
    pre: SymRegFile,
    hdr: SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
)
    requires
        sym_entry_compat(pre, hdr),
        ec.stages >= 2 && ec.iter == 0,
        forall|k: int|
            0 <= k < ec.acc_words.len() ==> ec.acc_words[k] == 0 && ec.acc_ideals[k] == Cut::point(
                0real,
            ),
        forall|k: int| 0 <= k < ec.acc_has_override.len() ==> !ec.acc_has_override[k],
        ec.acc_words.len() == ec.acc_ideals.len(),
        pre.agrees(s, l, inp, place, ctx, ec, th, iv),
    ensures
        hdr.agrees(s, l, inp, place, ctx, ec, th, iv),
{
    reveal(sym_entry_compat);
    reveal(SymRegFile::agrees);
    lemma_small_mod(0, ec.stages);
    lemma_basic_div(0, ec.stages as int);
    assert(0nat % ec.stages == 0 && 0nat / ec.stages == 0);
}

proof fn lemma_eval_sym_u32_backedge(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    b_v: SymU32,
    h_v: SymU32,
)
    requires
        ec.stages >= 2,
        match h_v {
            SymU32::Unknown => true,
            SymU32::LoopK => b_v is LoopKNext,
            SymU32::RingSlot => b_v is RingSlotAdv,
            SymU32::RingParity => b_v is RingParityAdv,
            SymU32::RingParityFlip => b_v is RingEmptyParityAdv,
            v => b_v == v && sym_u32_iter_indep(v),
        },
    ensures
        h_v is Unknown || eval_sym_u32(
            s,
            l,
            inp,
            place,
            ctx,
            SymEvalCtx { iter: ec.iter + 1, ..ec },
            h_v,
        ) == eval_sym_u32(s, l, inp, place, ctx, ec, b_v),
{
    match h_v {
        SymU32::Unknown
        | SymU32::LoopK
        | SymU32::RingSlot
        | SymU32::RingParity
        | SymU32::RingParityFlip
        | SymU32::SmemAddr { .. }
        | SymU32::SmemSwzAddr { .. }
        | SymU32::GmmaShr4 { .. }
        | SymU32::GmmaLo14 { .. } => {},
        _ => {},
    }
}

proof fn lemma_eval_sym_u64_backedge(
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    v: SymU64,
)
    requires
        ec.stages >= 2,
        sym_u64_iter_indep(v),
    ensures
        eval_sym_u64(l, inp, place, ctx, SymEvalCtx { iter: ec.iter + 1, ..ec }, v) == eval_sym_u64(
            l,
            inp,
            place,
            ctx,
            ec,
            v,
        ),
{
    match v {
        SymU64::GmmaWideLo14 { .. } | SymU64::GmmaDesc { .. } => {},
        _ => {},
    }
}

pub proof fn lemma_sym_backedge_agrees(
    back: SymRegFile,
    hdr: SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
)
    requires
        sym_backedge_compat(back, hdr),
        ec.stages >= 2,
        back.agrees(s, l, inp, place, ctx, ec, th, iv),
    ensures
        hdr.agrees(s, l, inp, place, ctx, SymEvalCtx { iter: ec.iter + 1, ..ec }, th, iv),
{
    reveal(sym_backedge_compat);
    reveal(SymRegFile::agrees);
    let ec2 = SymEvalCtx { iter: ec.iter + 1, ..ec };
    assert forall|i: int| 0 <= i < hdr.r@.len() implies match eval_sym_u32(
        s,
        l,
        inp,
        place,
        ctx,
        ec2,
        #[trigger] hdr.r@[i],
    ) {
        Some(v) => 0 <= v < 4294967296 && th.r[i] == Some(v),
        None => true,
    } by {
        lemma_eval_sym_u32_backedge(s, l, inp, place, ctx, ec, back.r@[i], hdr.r@[i]);
        assert(match eval_sym_u32(s, l, inp, place, ctx, ec, back.r@[i]) {
            Some(v) => 0 <= v < 4294967296 && th.r[i] == Some(v),
            None => true,
        });
    }
    assert forall|i: int| 0 <= i < hdr.rd@.len() implies match eval_sym_u64(
        l,
        inp,
        place,
        ctx,
        ec2,
        #[trigger] hdr.rd@[i],
    ) {
        Some(v) => 0 <= v < 18446744073709551616 && th.rd[i] == Some(v),
        None => true,
    } by {
        if !(hdr.rd@[i] is Unknown) {
            lemma_eval_sym_u64_backedge(l, inp, place, ctx, ec, hdr.rd@[i]);
            assert(match eval_sym_u64(l, inp, place, ctx, ec, back.rd@[i]) {
                Some(v) => 0 <= v < 18446744073709551616 && th.rd[i] == Some(v),
                None => true,
            });
        }
    }
    assert forall|i: int| 0 <= i < hdr.p@.len() implies match eval_sym_pred(
        ctx,
        ec2,
        #[trigger] hdr.p@[i],
    ) {
        Some(b) => th.p[i] == Some(b),
        None => true,
    } by {
        assert(match eval_sym_pred(ctx, ec, back.p@[i]) {
            Some(b) => th.p[i] == Some(b),
            None => true,
        });
    }
    assert forall|i: int| 0 <= i < hdr.f@.len() implies match eval_sym_f32(
        ec2,
        #[trigger] hdr.f@[i],
    ) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th.f[i] == Some(
            bits,
        ) && ideal_reg(th, iv, RegF32 { id: i as u32 }) == Some(cut) && (sym_f32_needs_override(
            ec2,
            hdr.f@[i],
        ) ==> iv.regs.get(i as u32) == Some(cut)),
        None => true,
    } by {
        assert(match eval_sym_f32(ec, back.f@[i]) {
            Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th.f[i]
                == Some(bits) && ideal_reg(th, iv, RegF32 { id: i as u32 }) == Some(cut) && (
            sym_f32_needs_override(ec, back.f@[i]) ==> iv.regs.get(i as u32) == Some(cut)),
            None => true,
        });
    }
}

proof fn lemma_pure_line_no_collective(
    l: &CoreLaunch,
    env: SymEnv,
    line: FlatPtxLine,
    pre: SymRegFile,
    post: SymRegFile,
    allow_mul: bool,
    scope: CollectiveScope,
)
    requires
        pure_line_at(l, env, line, pre, post, allow_mul),
    ensures
        line is Inst,
        !line_in_scope(line, scope),
{
    reveal(pure_line_at);
}

proof fn lemma_plan_branch_is_known(
    plan: &PipelinePlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    bpc: int,
)
    requires
        plan.valid(s, p, l, lines),
        0 <= bpc < lines.len(),
        lines[bpc] is BranchIf,
    ensures
        bpc == plan.init_br_pc || bpc == plan.prod_br_pc || bpc == plan.wait_empty_pc + 1 || bpc
            == plan.wait_full_pc + 1 || bpc == plan.loop_br_pc,
{
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    reveal(mma_compute_sites_ok);
    reveal(PipelinePlan::pure_lines_valid);
    if !(bpc == plan.init_br_pc || bpc == plan.prod_br_pc || bpc == plan.wait_empty_pc + 1 || bpc
        == plan.wait_full_pc + 1 || bpc == plan.loop_br_pc) {
        assert(plan.is_pure_pc(bpc as usize)) by {
            if exists|i: int| 0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc == bpc {
                let i = choose|i: int|
                    0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc == bpc;
                assert(lines[bpc] is Inst);
            }
            if exists|i: int| 0 <= i < plan.store_sites@.len() && plan.store_sites@[i].pc == bpc {
                let i = choose|i: int|
                    0 <= i < plan.store_sites@.len() && plan.store_sites@[i].pc == bpc;
                assert(lines[bpc] is Inst);
            }
            if is_compute_pc(&plan.compute, bpc as usize) {
                assert(lines[bpc] is Inst);
            }
        }
        lemma_pure_line_no_collective(
            l,
            plan.env,
            lines[bpc],
            plan.sym_at@[bpc],
            plan.next_sym_after(bpc as usize),
            bpc >= plan.loop_exit_pc as int,
            CollectiveScope::Block,
        );
    }
}

proof fn lemma_plan_loop_branch_controls(
    plan: &PipelinePlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
)
    requires
        plan.valid(s, p, l, lines),
    ensures
        !branch_controls_scope(lines, plan.loop_br_pc as int, CollectiveScope::Block),
        match plan.kind {
            PipelineKind::WgmmaSs { .. } => {
                &&& !branch_controls_scope(lines, plan.loop_br_pc as int, CollectiveScope::Warp)
                &&& branch_controls_scope(lines, plan.loop_br_pc as int, CollectiveScope::Warpgroup)
            },
            PipelineKind::MmaSync { .. } => {
                &&& branch_controls_scope(lines, plan.loop_br_pc as int, CollectiveScope::Warp)
                &&& !branch_controls_scope(
                    lines,
                    plan.loop_br_pc as int,
                    CollectiveScope::Warpgroup,
                )
            },
        },
{
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    reveal(mma_compute_sites_ok);
    reveal(PipelinePlan::pure_lines_valid);
    let bpc = plan.loop_br_pc as int;
    assert(guards::join(lines, bpc) == plan.loop_exit_pc as int);
    match (plan.kind, &plan.compute) {
        (PipelineKind::WgmmaSs { .. }, ComputeSites::Wgmma { fence_pc, .. }) => {
            assert(bpc < *fence_pc < plan.loop_exit_pc && line_in_scope(
                lines[*fence_pc as int],
                CollectiveScope::Warpgroup,
            ));
            assert forall|i: int| bpc < i < plan.loop_exit_pc as int implies !line_in_scope(
                #[trigger] lines[i],
                CollectiveScope::Block,
            ) && !line_in_scope(lines[i], CollectiveScope::Warp) by {
                let iu = i as usize;
                if plan.is_pure_pc(iu) {
                    lemma_pure_line_no_collective(
                        l,
                        plan.env,
                        lines[i],
                        plan.sym_at@[i],
                        plan.next_sym_after(iu),
                        false,
                        CollectiveScope::Block,
                    );
                    lemma_pure_line_no_collective(
                        l,
                        plan.env,
                        lines[i],
                        plan.sym_at@[i],
                        plan.next_sym_after(iu),
                        false,
                        CollectiveScope::Warp,
                    );
                }
            }
        },
        (PipelineKind::MmaSync { .. }, ComputeSites::Mma { loads, .. }) => {
            let l0 = loads@[0].pc;
            assert(bpc < l0 < plan.loop_exit_pc && line_in_scope(
                lines[l0 as int],
                CollectiveScope::Warp,
            ));
            assert forall|i: int| bpc < i < plan.loop_exit_pc as int implies !line_in_scope(
                #[trigger] lines[i],
                CollectiveScope::Block,
            ) && !line_in_scope(lines[i], CollectiveScope::Warpgroup) by {
                let iu = i as usize;
                if plan.is_pure_pc(iu) {
                    lemma_pure_line_no_collective(
                        l,
                        plan.env,
                        lines[i],
                        plan.sym_at@[i],
                        plan.next_sym_after(iu),
                        false,
                        CollectiveScope::Block,
                    );
                    lemma_pure_line_no_collective(
                        l,
                        plan.env,
                        lines[i],
                        plan.sym_at@[i],
                        plan.next_sym_after(iu),
                        false,
                        CollectiveScope::Warpgroup,
                    );
                }
            }
        },
        _ => {},
    }
}

/// Extract compact `RingLayout` <-> `PipelineKind` tile dimensions from `compute_valid`
/// without exposing `ComputeSites` quantifiers to callers.
pub proof fn lemma_plan_rl_kind_valid(
    plan: &PipelinePlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
)
    requires
        plan.valid(s, p, l, lines),
    ensures
        match plan.kind {
            PipelineKind::WgmmaSs { n_dim, k_steps } => plan.rl.num_threads == 128 && plan.rl.tile_m
                == 64 && plan.rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32
                || n_dim == 64) && (k_steps == 1 || k_steps == 2 || k_steps == 4) && plan.rl.tile_k
                == 16 * k_steps,
            PipelineKind::MmaSync { m_panels, n_panels, k_steps } => plan.rl.num_threads == 32 && (
            m_panels == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                && (k_steps == 1 || k_steps == 2 || k_steps == 4) && plan.rl.tile_m == 16 * m_panels
                && plan.rl.tile_n == 8 * n_panels && plan.rl.tile_k == 16 * k_steps,
        },
{
    reveal(PipelinePlan::compute_valid);
}

/// `SymRegFile::agrees` is invariant under changing `th.pc`.
pub proof fn lemma_sym_agrees_with_pc(
    sym: SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    new_pc: nat,
    iv: IdealValues,
)
    requires
        sym.agrees(s, l, inp, place, ctx, ec, th, iv),
    ensures
        sym.agrees(s, l, inp, place, ctx, ec, spec_with_pc(th, new_pc), iv),
{
    reveal(SymRegFile::agrees);
}

proof fn lemma_compute_pc_gt_wf(
    plan: &PipelinePlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    pc: usize,
)
    requires
        plan.compute_valid(l, lines),
        is_compute_pc(&plan.compute, pc),
    ensures
        pc > plan.wait_full_pc + 1,
{
    reveal(PipelinePlan::compute_valid);
    match &plan.compute {
        ComputeSites::Wgmma { step_pcs, .. } => {
            reveal(wgmma_pcs_sorted);
            if exists|k: int| 0 <= k < step_pcs@.len() && step_pcs@[k] == pc {
                let k = choose|k: int| 0 <= k < step_pcs@.len() && step_pcs@[k] == pc;
                assert(step_pcs@[k] >= step_pcs@[0]);
            }
        },
        ComputeSites::Mma { loads, steps } => {
            reveal(mma_compute_sites_ok);
            if exists|k: int| 0 <= k < loads@.len() && loads@[k].pc == pc {
                let k = choose|k: int| 0 <= k < loads@.len() && loads@[k].pc == pc;
                assert(loads@[k].pc > plan.wait_full_pc + 1);
            }
            if exists|k: int| 0 <= k < steps@.len() && steps@[k].pc == pc {
                let k = choose|k: int| 0 <= k < steps@.len() && steps@[k].pc == pc;
                assert(steps@[k].pc > plan.wait_full_pc + 1);
            }
        },
    }
}

/// Exact `branch_controls_scope` characterization for every `BranchIf` in a valid `PipelinePlan`.
pub proof fn lemma_plan_branch_controls(
    plan: &PipelinePlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    bpc: int,
    scope: CollectiveScope,
)
    requires
        plan.valid(s, p, l, lines),
        0 <= bpc < lines.len(),
        lines[bpc] is BranchIf,
    ensures
        bpc == plan.init_br_pc || bpc == plan.prod_br_pc || bpc == plan.wait_empty_pc + 1 || bpc
            == plan.wait_full_pc + 1 || bpc == plan.loop_br_pc,
        scope is Block ==> !branch_controls_scope(lines, bpc, scope),
        bpc != plan.loop_br_pc ==> !branch_controls_scope(lines, bpc, scope),
        bpc == plan.loop_br_pc ==> (match plan.kind {
            PipelineKind::WgmmaSs { .. } => {
                &&& !branch_controls_scope(lines, bpc, CollectiveScope::Warp)
                &&& branch_controls_scope(lines, bpc, CollectiveScope::Warpgroup)
            },
            PipelineKind::MmaSync { .. } => {
                &&& branch_controls_scope(lines, bpc, CollectiveScope::Warp)
                &&& !branch_controls_scope(lines, bpc, CollectiveScope::Warpgroup)
            },
        }),
{
    lemma_plan_branch_is_known(plan, s, p, l, lines, bpc);
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::pure_lines_valid);
    if bpc == plan.wait_empty_pc + 1 || bpc == plan.wait_full_pc + 1 {
        assert(guards::join(lines, bpc) == bpc);
    } else if bpc == plan.init_br_pc {
        assert(guards::join(lines, bpc) == plan.init_join_pc as int) by {
            let prev_pc = (plan.init_join_pc - 1) as usize;
            assert(!(lines[prev_pc as int] is Branch)) by {
                if prev_pc != plan.init_fence_pc {
                    assert(plan.is_pure_pc(prev_pc)) by {
                        if exists|k: int|
                            0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == prev_pc {
                            let k = choose|k: int|
                                0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc
                                    == prev_pc;
                            assert(plan.init_sites@[k].pc < plan.init_fence_pc);
                        }
                        if exists|k: int|
                            0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == prev_pc {
                            let k = choose|k: int|
                                0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc
                                    == prev_pc;
                            assert(plan.store_sites@[k].pc > plan.loop_exit_pc);
                        }
                        if is_compute_pc(&plan.compute, prev_pc) {
                            lemma_compute_pc_gt_wf(plan, l, lines, prev_pc);
                        }
                    }
                    lemma_pure_line_no_collective(
                        l,
                        plan.env,
                        lines[prev_pc as int],
                        plan.sym_at@[prev_pc as int],
                        plan.next_sym_after(prev_pc),
                        false,
                        scope,
                    );
                }
            }
        }
        assert forall|i: int| bpc < i < plan.init_join_pc as int implies !line_in_scope(
            #[trigger] lines[i],
            scope,
        ) by {
            if i != plan.init_fence_pc && !(exists|k: int|
                0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == i) {
                let iu = i as usize;
                assert(plan.is_pure_pc(iu)) by {
                    if exists|k: int|
                        0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == iu {
                        let k = choose|k: int|
                            0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == iu;
                        assert(plan.store_sites@[k].pc > plan.loop_exit_pc);
                    }
                    if is_compute_pc(&plan.compute, iu) {
                        lemma_compute_pc_gt_wf(plan, l, lines, iu);
                    }
                }
                lemma_pure_line_no_collective(
                    l,
                    plan.env,
                    lines[i],
                    plan.sym_at@[i],
                    plan.next_sym_after(iu),
                    false,
                    scope,
                );
            }
        }
    } else if bpc == plan.prod_br_pc {
        assert(guards::join(lines, bpc) == plan.prod_join_pc as int) by {
            let prev_pc = (plan.prod_join_pc - 1) as usize;
            if prev_pc != plan.prod_sites[2].pc {
                assert(plan.is_pure_pc(prev_pc)) by {
                    if exists|k: int|
                        0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == prev_pc {
                        let k = choose|k: int|
                            0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == prev_pc;
                        assert(plan.init_sites@[k].pc < plan.init_fence_pc);
                    }
                    if exists|k: int|
                        0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == prev_pc {
                        let k = choose|k: int|
                            0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == prev_pc;
                        assert(plan.store_sites@[k].pc > plan.loop_exit_pc);
                    }
                    if is_compute_pc(&plan.compute, prev_pc) {
                        lemma_compute_pc_gt_wf(plan, l, lines, prev_pc);
                    }
                }
                lemma_pure_line_no_collective(
                    l,
                    plan.env,
                    lines[prev_pc as int],
                    plan.sym_at@[prev_pc as int],
                    plan.next_sym_after(prev_pc),
                    false,
                    scope,
                );
            }
        }
        assert forall|i: int| bpc < i < plan.prod_join_pc as int implies !line_in_scope(
            #[trigger] lines[i],
            scope,
        ) by {
            let iu = i as usize;
            if iu != plan.wait_empty_pc - 1 && iu != plan.wait_empty_pc && iu != plan.wait_empty_pc
                + 1 && iu != plan.prod_sites[0].pc && iu != plan.prod_sites[1].pc && iu
                != plan.prod_sites[2].pc {
                assert(plan.is_pure_pc(iu)) by {
                    if exists|k: int|
                        0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == iu {
                        let k = choose|k: int|
                            0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == iu;
                        assert(plan.init_sites@[k].pc < plan.init_fence_pc);
                    }
                    if exists|k: int|
                        0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == iu {
                        let k = choose|k: int|
                            0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == iu;
                        assert(plan.store_sites@[k].pc > plan.loop_exit_pc);
                    }
                    if is_compute_pc(&plan.compute, iu) {
                        lemma_compute_pc_gt_wf(plan, l, lines, iu);
                    }
                }
                lemma_pure_line_no_collective(
                    l,
                    plan.env,
                    lines[i],
                    plan.sym_at@[i],
                    plan.next_sym_after(iu),
                    false,
                    scope,
                );
            }
        }
    } else {
        lemma_plan_loop_branch_controls(plan, s, p, l, lines);
    }
}

} // verus!
