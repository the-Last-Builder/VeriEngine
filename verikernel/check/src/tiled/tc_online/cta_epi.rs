//! Instruction scopes and safety for the output phase.
use super::cta_ctx::*;
use super::cta_epi_access::*;
use super::cta_epi_bar::*;
use super::cta_epi_events::*;
use super::cta_epi_fence::*;
use super::cta_epi_inv::*;
use super::cta_epi_math::*;
use super::cta_epi_norm::*;
use super::cta_epi_plan::*;
use super::cta_epi_progress::*;
use super::cta_epi_read::*;
use super::cta_epi_retire::*;
use super::cta_epi_st::*;
use super::cta_epi_st_plan::*;
use super::cta_epi_store::*;
use super::cta_epi_store_plan::*;
use super::cta_epi_warp::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_sym_aux::*;
use super::plan_epi::*;
use super::plan_pat::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_epi_stage_scope(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.plan.pcs.epi_st_pc as nat <= pc < ctx.plan.pcs.epi_fence_pc as nat,
    ensures
        ({
            let ln = ctx.lines()[pc as int];
            &&& line_in_scope(ln, CollectiveScope::Warp) == epi_pc_is_warp(ctx, pc)
            &&& !(ln->Inst_inst is BulkWaitGroup)
            &&& !line_in_scope(ln, CollectiveScope::Block)
            &&& !line_in_scope(ln, CollectiveScope::Warpgroup)
        }),
{
    hide(swizzled_xor128b_at);
    lemma_epi_st_decode(ctx, pc);
    let ord = epi_st_ord(ctx, pc);
    let sw = epi_st_swz(ctx, ord);
    let sub = epi_st_sub(ctx, pc);
    if sw <= pc < sw + 6 {
        lemma_epi_swizzle_line(ctx, ord, pc);
    } else if pc < sw {
        if 0 <= sub < 4 {
            assert(ctx.lines()[pc as int]->Inst_inst is CvtRnBf16x2F32);
        } else {
            assert(ctx.lines()[pc as int]->Inst_inst is AddU32);
        }
    }
}

pub proof fn lemma_epi_line_scope(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.plan.pcs.loop_exit_pc as nat <= pc <= ctx.plan.pcs.ret_pc as nat,
    ensures
        ({
            let ln = ctx.lines()[pc as int];
            &&& line_in_scope(ln, CollectiveScope::Warp) == epi_pc_is_warp(ctx, pc)
            &&& line_in_scope(ln, CollectiveScope::Block) == epi_pc_is_block(ctx, pc)
            &&& !line_in_scope(ln, CollectiveScope::Warpgroup)
            &&& (ln == (FlatPtxLine::Inst { inst: KernelInst::BarSync })) == epi_pc_is_block(
                ctx,
                pc,
            )
            &&& (pc == ctx.plan.pcs.ret_pc as nat ==> ln is Ret)
            &&& (ln is Inst && ln->Inst_inst is BulkWaitGroup ==> pc == ctx.plan.epi.store_end_pc
                - 1)
            &&& (pc == ctx.plan.epi.store_end_pc - 1 ==> ln == (FlatPtxLine::Inst {
                inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
            }))
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(epi_st_half_valid);
    hide(epi_tma_stores_valid);
    hide(tma_store_4d_at);
    lemma_epi_layout(ctx);
    lemma_epi_geometry(ctx);
    let p = ctx.plan.pcs;
    let ln = ctx.lines()[pc as int];
    if pc < p.epi_st_pc as nat {
        lemma_epi_norm_plan(ctx);
        let s = p.epi_rcp_pc as int + 3;
        if s <= pc < p.epi_bar0_pc as nat {
            let oi = pc as int - s;
            assert(ctx.lines()[s + oi]->Inst_inst is MulRnF32);
        }
    } else if pc < p.epi_fence_pc as nat {
        lemma_epi_stage_scope(ctx, pc);
    } else if pc < p.epi_store_if_pc as nat {
        lemma_epi_st_plan(ctx);
    } else if pc < p.ret_pc as nat {
        lemma_epi_store_line(ctx, pc as int);
    } else {
        lemma_epi_store_plan(ctx);
    }
}

pub proof fn lemma_epi_single_next(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        tc_epi_live(ctx),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.pending_wgmmas.len() == 0,
        ctx.plan.pcs.loop_exit_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.ret_pc as nat,
        !epi_pc_is_warp(ctx, pre.threads[t].pc),
        !epi_pc_is_block(ctx, pre.threads[t].pc),
        pre.threads[t].pc == ctx.plan.epi.store_end_pc - 1 ==> pre.pending_stores.len() == 0,
    ensures
        ({
            let (post, g2) = res;
            &&& tc_step_env(ctx).step_single(pre, post, t)
            &&& tc_cta_inv(ctx, post, g2) && tc_epi_local_inv(ctx, post, g2)
            &&& post.threads[t].pc > pre.threads[t].pc
            &&& post.pending_wgmmas == pre.pending_wgmmas
            &&& (forall|u: int|
                0 <= u < ctx.n_threads() && u != t ==> (#[trigger] post.threads[u])
                    == pre.threads[u])
            &&& cta_step(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members(),
                pre,
                post,
            )
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    lemma_epi_layout(ctx);
    lemma_epi_geometry(ctx);
    reveal(tc_inv_shapes);
    let pc = pre.threads[t].pc;
    let p = ctx.plan.pcs;
    let (post, g2) = if pc < p.epi_st_pc as nat {
        lemma_epi_norm_next(ctx, pre, g, t)
    } else if pc < p.epi_fence_pc as nat {
        lemma_epi_st_next(ctx, pre, g, t)
    } else if pc == p.epi_fence_pc as nat {
        lemma_epi_fence_next(ctx, pre, g, t)
    } else {
        lemma_epi_store_next(ctx, pre, g, t)
    };
    reveal(cta_step);
    (post, g2)
}

/// All threads have exited the loop. Earlier exits can already normalize
/// using the individual warpgroup condition in `lemma_epi_norm_next`.
pub open spec fn epi_active(ctx: TcCtaCtx, st: CtaState) -> bool {
    &&& st.pending_wgmmas.len() == 0
    &&& forall|t: int|
        0 <= t < ctx.n_threads() ==> (#[trigger] st.threads[t]).pc
            >= ctx.plan.pcs.loop_exit_pc as nat
}

pub proof fn lemma_epi_state_safe(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_epi_live(ctx),
        tc_cta_inv(ctx, st, g),
        tc_epi_local_inv(ctx, st, g),
        epi_active(ctx, st),
    ensures
        cta_state_safe(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            st,
        ),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    let n = ctx.n_threads();
    let lines = ctx.lines();
    assert forall|t: int| 0 <= t < n implies {
        let th = #[trigger] st.threads[t];
        &&& th.pc < lines.len()
        &&& spec_state_well_formed(th)
        &&& match lines[th.pc as int] {
            FlatPtxLine::Ret => true,
            line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                line,
                CollectiveScope::Warp,
            ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
            FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } => {
                max_pending <= 7
            },
            _ => exists|next: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place(),
                    lines,
                    ctx.members(),
                    st,
                    next,
                    t,
                ),
        }
    } by {
        let pc = st.threads[t].pc;
        lemma_epi_line_scope(ctx, pc);
        if pc < ctx.plan.pcs.ret_pc as nat && pc != ctx.plan.epi.store_end_pc - 1
            && !epi_pc_is_warp(ctx, pc) && !epi_pc_is_block(ctx, pc) {
            let (post, g2) = lemma_epi_single_next(ctx, st, g, t);
            assert(cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                lines,
                ctx.members(),
                st,
                post,
                t,
            ));
        }
    }
    assert forall|gw: int| 0 <= gw && 32 * gw + 32 <= n implies {
        let pc = (#[trigger] st.threads[32 * gw]).pc;
        (line_in_scope(lines[pc as int], CollectiveScope::Warp) && (forall|l: int|
            0 <= l < 32 ==> (#[trigger] st.threads[32 * gw + l]).pc == pc)) ==> exists|
            post: CtaState,
        | #[trigger]
            cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                lines,
                ctx.members(),
                st,
                post,
                gw,
                pc,
            )
    } by {
        let pc = st.threads[32 * gw].pc;
        lemma_epi_line_scope(ctx, pc);
        if epi_warp_ready(ctx, st, gw, pc) {
            let post = lemma_epi_warp_next(ctx, st, g, gw, pc);
            assert(cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                lines,
                ctx.members(),
                st,
                post,
                gw,
                pc,
            ));
        }
    }
    assert forall|wg: int| 0 <= wg && 128 * wg + 128 <= n implies !line_in_scope(
        lines[(#[trigger] st.threads[128 * wg]).pc as int],
        CollectiveScope::Warpgroup,
    ) by {
        lemma_epi_line_scope(ctx, st.threads[128 * wg].pc);
    }
    if forall|t: int| 0 <= t < n ==> (#[trigger] st.threads[t]).pc == st.threads[0].pc {
        reveal(tc_inv_threads);
        assert forall|t: int| 0 <= t < n implies (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0]
            && st.block_branch_history[t] == st.block_branch_history[0] by {
            assert(tc_th_epi_ok(ctx, st, g, t));
            assert(tc_th_epi_ok(ctx, st, g, 0));
        }
    }
    reveal(cta_state_safe);
}

/// A smallest PC is enabled, or a pending store can take its next service step.
pub proof fn lemma_epi_canonical_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        tc_epi_live(ctx),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_active(ctx, pre),
        exists|t: int|
            0 <= t < ctx.n_threads() && (#[trigger] pre.threads[t]).pc < ctx.plan.pcs.ret_pc as nat,
        (forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc
                == ctx.plan.pcs.epi_bar0_pc as nat) ==> epi_entry(ctx, pre, g),
    ensures
        ({
            let (post, g2) = res;
            &&& cta_step(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members(),
                pre,
                post,
            )
            &&& tc_cta_inv(ctx, post, g2) && tc_epi_local_inv(ctx, post, g2)
            &&& epi_active(ctx, post)
            &&& (forall|u: int|
                0 <= u < ctx.n_threads() ==> (#[trigger] post.threads[u]).pc >= pre.threads[u].pc
                    && g2.th[u].iter == g.th[u].iter)
            &&& ((exists|u: int|
                0 <= u < ctx.n_threads() && (#[trigger] post.threads[u]).pc > pre.threads[u].pc)
                || post.pending_stores.len() < pre.pending_stores.len() || (0
                < pre.pending_stores.len() == post.pending_stores.len()
                && !pre.pending_stores[0].smem_read_done && post.pending_stores[0].smem_read_done))
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    let t = lemma_epi_min(pre, ctx.n_threads() as int);
    let pc = pre.threads[t].pc;
    lemma_epi_converged(ctx, pre, g, t);
    let (post, g2) = if epi_pc_is_block(ctx, pc) {
        let post = lemma_epi_block_next(ctx, pre, g, pc);
        assert(post.threads[t].pc > pc);
        (post, epi_bar_ghost(ctx, g, pc))
    } else if epi_pc_is_warp(ctx, pc) {
        let gw = t / 32;
        let post = lemma_epi_warp_next(ctx, pre, g, gw, pc);
        let g2 = lemma_epi_st_warp_step(ctx, pre, post, g, gw, pc);
        assert(post.threads[32 * gw + 0].pc == pc + 1);
        reveal(cta_step);
        (post, g2)
    } else if pc == ctx.plan.epi.store_end_pc - 1 && pre.pending_stores.len() > 0 {
        reveal(tc_inv_pending);
        assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
        let post = lemma_tma_store_progress_exists(ctx, pre, g);
        let g2 = if epi_read_step(ctx, pre, post, 0) {
            lemma_tma_store_read_preserves(ctx, pre, post, g, 0)
        } else {
            lemma_tma_retire_preserves(ctx, pre, post, g, 0)
        };
        (post, g2)
    } else {
        lemma_epi_single_next(ctx, pre, g, t)
    };
    assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] post.threads[u]).pc
        >= pre.threads[u].pc by {
        if u != t && !epi_pc_is_block(ctx, pc) && !epi_pc_is_warp(ctx, pc) {
            assert(post.threads[u].pc == pre.threads[u].pc);
        }
    }
    assert(epi_active(ctx, post));
    reveal(tc_inv_threads);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] post.threads[u]).pc
        >= pre.threads[u].pc && g2.th[u].iter == g.th[u].iter by {
        assert(tc_th_epi_ok(ctx, pre, g, u));
        assert(tc_th_epi_ok(ctx, post, g2, u));
    }
    (post, g2)
}

} // verus!
