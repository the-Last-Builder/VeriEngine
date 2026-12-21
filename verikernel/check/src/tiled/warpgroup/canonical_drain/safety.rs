//! Local safety for consumer instructions.
use super::super::consumer_frame::cons_helpers::*;
use super::super::consumer_frame::cons_wgmma_sync::*;
use super::super::consumer_frame::dispatch::*;
use super::super::consumer_frame::*;
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

use super::super::consumer_frame::wgmma_sync_model::*;
use super::super::producer_frame::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::operational::*;

verus! {

proof fn lemma_converged_history(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, wg: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        plan.pcs.cons_wgmma_fence_pc <= st.threads[128 * wg].pc <= plan.pcs.cons_wgmma_wait_pc,
        forall|i: int|
            0 <= i < 128 ==> (#[trigger] st.threads[128 * wg + i]).pc == st.threads[128 * wg].pc,
    ensures
        forall|t: int|
            128 * wg <= t < 128 * wg + 128 ==> (#[trigger] st.threads[t]).pc == st.threads[128
                * wg].pc && st.wg_branch_history[t] == st.wg_branch_history[128 * wg],
{
    lemma_cons_wg_pc_order(ctx, plan);
    let pcs = plan.pcs;
    let leader = 128 * wg;
    let pc = st.threads[leader].pc;
    assert forall|t: int| leader <= t < leader + 128 implies (#[trigger] st.threads[t]).pc == pc
        && st.wg_branch_history[t] == st.wg_branch_history[leader] by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        let lt = t - leader;
        let cw = wg - 1;
        assert(st.threads[leader + lt] == st.threads[t] && st.threads[leader + lt].pc == pc);
        assert(st.threads[128 + 128 * cw] == st.threads[leader]);
        assert(st.threads[128 + 128 * cw + lt].pc == pc && st.threads[128 + 128 * cw].pc == pc);
        assert(g.wgmma_k[cw] <= plan.layout.k_steps);
        assert(wg_cons_wgmma_iter(pcs, g, st, 128 * cw + lt) == wg_cons_wgmma_iter(
            pcs,
            g,
            st,
            128 * cw,
        ));
        assert(g.cons_iter[128 * cw + lt] == g.cons_iter[128 * cw]);
        assert(st.wg_branch_history[t] == st.wg_branch_history[leader]);
    }
}

proof fn lemma_sync_ready(ctx: WgCtx, st: CtaState, wg: int, pc: nat)
    requires
        cta_state_shapes(st, st.threads.len()),
        0 <= wg,
        128 * wg + 128 <= st.threads.len(),
        pc < ctx.lines().len(),
        ctx.lines()[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })
            || ctx.lines()[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup })
            || ctx.lines()[pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
        }),
        forall|t: int|
            128 * wg <= t < 128 * wg + 128 ==> (#[trigger] st.threads[t]).pc == pc
                && st.wg_branch_history[t] == st.wg_branch_history[128 * wg],
    ensures
        exists|next: CtaState| #[trigger]
            cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), st, next, wg, pc),
{
    let d = wg_sync_desc(ctx, wg, pc);
    if ctx.lines()[pc as int]->Inst_inst is WgmmaFence {
        let _ = lemma_wg_model_fence(d, st);
    } else if ctx.lines()[pc as int]->Inst_inst is WgmmaCommitGroup {
        let _ = lemma_wg_model_commit(d, st);
    } else {
        let _ = lemma_wg_model_wait_zero(d, st);
    }
}

#[verifier::rlimit(40)]
pub proof fn lemma_wg_ready(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, wg: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        line_in_scope(ctx.lines()[st.threads[128 * wg].pc as int], CollectiveScope::Warpgroup),
        forall|i: int|
            0 <= i < 128 ==> (#[trigger] st.threads[128 * wg + i]).pc == st.threads[128 * wg].pc,
    ensures
        ({
            let pc = st.threads[128 * wg].pc;
            (exists|next: CtaState| #[trigger]
                cta_step_warpgroup(
                    &ctx.l,
                    ctx.svc,
                    ctx.c,
                    ctx.place(),
                    ctx.lines(),
                    st,
                    next,
                    wg,
                    pc,
                )) || (!g.wg_reg_done[0] && pc == plan.pcs.cons_inc_pc
                && spec_setmaxnreg_inc_wait_safe(&ctx.l, ctx.lines(), st, ctx.n_threads(), wg, pc))
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let leader = 128 * wg;
    let pc = st.threads[leader].pc;
    let pcs = plan.pcs;
    lemma_consumer_pc(ctx, plan, st, g, leader);
    if pc == pcs.cons_inc_pc {
        lemma_cons_setmaxnreg_inc_ready(ctx, plan, st, g, wg);
    } else if issue_pc(plan, pc) {
        lemma_issue_index(ctx, plan, st, g, wg);
        cons_wgmma_issue::lemma_cons_wgmma_issue_exists(ctx, plan, st, g, wg);
    } else {
        assert(cta_state_shapes(st, ctx.n_threads())) by {
            reveal(wg_cta_inv);
            reveal(wg_prologue_inv);
        }
        lemma_converged_history(ctx, plan, st, g, wg);

        assert(ctx.lines()[pcs.cons_wgmma_fence_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::WgmmaFence,
        }) && ctx.lines()[pcs.cons_commit_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::WgmmaCommitGroup,
        }) && ctx.lines()[pcs.cons_wgmma_wait_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
        })) by {
            reveal(wg_plan_valid);
            reveal(wg_cons_epi_valid);
        }
        lemma_sync_ready(ctx, st, wg, pc);
    }
}

pub proof fn lemma_safe(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
    ensures
        cta_state_safe(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            st,
        ),
{
    lemma_producer_or_prologue_safe(ctx, plan, st, g);
    lemma_wg_layout_dims(ctx, plan);
    let n = ctx.n_threads();
    let lines = ctx.lines();
    assert(cta_threads_well_formed(st)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    }
    assert forall|t: int| 0 <= t < n implies {
        let th = #[trigger] st.threads[t];
        &&& th.pc < lines.len() && spec_state_well_formed(th)
        &&& match lines[th.pc as int] {
            FlatPtxLine::Ret => true,
            line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                line,
                CollectiveScope::Warp,
            ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
            FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } => max_pending
                <= 7,
            _ => exists|post: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place(),
                    lines,
                    ctx.members,
                    st,
                    post,
                    t,
                ),
        }
    } by {
        if g.bar_done && 128 <= t {
            super::single::lemma_single_safe(ctx, plan, st, g, t);
        }
    }
    assert forall|w: int| 0 <= w && 32 * w + 32 <= n implies {
        let pc = (#[trigger] st.threads[32 * w]).pc;
        (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warp) && (forall|
            i: int,
        |
            0 <= i < 32 ==> (#[trigger] st.threads[32 * w + i]).pc == pc)) ==> exists|
            next: CtaState,
        | #[trigger]
            cta_step_warp(&ctx.l, ctx.svc, ctx.c, ctx.place(), lines, ctx.members, st, next, w, pc)
    } by {
        let pc = st.threads[32 * w].pc;
        if g.bar_done && w >= 4 && line_in_scope(lines[pc as int], CollectiveScope::Warp) && (
        forall|i: int| 0 <= i < 32 ==> (#[trigger] st.threads[32 * w + i]).pc == pc) {
            lemma_consumer_pc(ctx, plan, st, g, 32 * w);
            if let WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } = plan.epilogue {
                let ch = choose|ch: int|
                    0 <= ch < stmatrix_sites@.len() && (#[trigger] stmatrix_sites@[ch]).pc == pc;
                cons_epi_tma_stmatrix::lemma_cons_epi_stmatrix_exists(ctx, plan, st, g, w - 4, ch);
            }
        }
    }
    assert forall|wg: int| 0 <= wg && 128 * wg + 128 <= n implies {
        let pc = (#[trigger] st.threads[128 * wg]).pc;
        (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warpgroup) && (forall|
            i: int,
        |
            0 <= i < 128 ==> (#[trigger] st.threads[128 * wg + i]).pc == pc)) ==> ((exists|
            next: CtaState,
        | #[trigger]
            cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), lines, st, next, wg, pc))
            || spec_setmaxnreg_inc_wait_safe(&ctx.l, lines, st, n, wg, pc))
    } by {
        let pc = st.threads[128 * wg].pc;
        if pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warpgroup) && (
        forall|i: int| 0 <= i < 128 ==> (#[trigger] st.threads[128 * wg + i]).pc == pc) {
            if wg == 0 {
                assert forall|t: int| 0 <= t < 128 implies (#[trigger] st.threads[t]).pc
                    == st.threads[0].pc by {
                    assert(st.threads[128 * wg + t].pc == pc);
                }
                assert(exists|next: CtaState| #[trigger]
                    cta_step_warpgroup(
                        &ctx.l,
                        ctx.svc,
                        ctx.c,
                        ctx.place(),
                        lines,
                        st,
                        next,
                        0,
                        st.threads[0].pc,
                    ));
            } else {
                assert(g.bar_done);
                lemma_wg_ready(ctx, plan, st, g, wg);
            }
        }
    }
    reveal(cta_state_safe);
}

} // verus!
