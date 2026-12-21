//! Step preservation for the consumer warpgroups.
pub mod branch_step;
pub mod cons_arrival;
pub mod cons_arrive_args;
pub mod cons_branch;
pub mod cons_epi_frame;
pub mod cons_epi_global;
pub mod cons_epi_intro;
pub mod cons_epi_tma_cvt;
pub mod cons_epi_tma_s2g;
pub mod cons_epi_tma_stmatrix;
pub mod cons_epi_tma_sync;
pub mod cons_filling;
pub mod cons_frame_epi;
pub mod cons_frame_inv;
pub mod cons_frame_slots;
pub mod cons_helpers;
pub mod cons_inv_intro;
pub mod cons_loop_ctrl;
pub mod cons_loop_mbar;
pub mod cons_loop_pure;
pub mod cons_loop_wait;
pub mod cons_registers;
pub mod cons_slot_intro;
pub mod cons_wgmma_cell;
pub mod cons_wgmma_issue;
pub mod cons_wgmma_sync;
pub mod cons_wgmma_wait;
pub mod dispatch;
pub mod epi_control;
pub mod epi_cvt_args;
pub mod epi_cvt_fence;
pub mod epi_fence;
pub mod epi_fence_memory;
pub mod epi_geom;
pub mod epi_global_store;
pub mod epi_leader;
pub mod epi_memory;
pub mod epi_output_ok;
pub mod epi_packed;
pub mod epi_poll;
pub mod epi_ready;
pub mod epi_retry;
pub mod epi_snapshot;
pub mod epi_stmatrix_cells;
pub mod epi_stmatrix_exists;
pub mod epi_stmatrix_frame;
pub mod epi_stmatrix_step;
pub mod epi_tma_issue;
pub mod epi_tma_service;
pub mod global_address;
pub mod global_frame;
pub mod matrix_cells;
pub mod matrix_effects;
pub mod matrix_inputs;
pub mod matrix_layout;
pub mod matrix_memory;
pub mod matrix_packed;
pub mod matrix_site;
pub mod matrix_store;
pub mod matrix_threads;
pub mod matrix_writes;
pub mod mbar_model;
pub mod operands;
pub mod pure_step_uniq;
pub mod result;
pub mod scope;
pub mod store_event;
pub mod wgmma_dot;
pub mod wgmma_fence;
pub mod wgmma_half;
pub mod wgmma_issue_inv;
pub mod wgmma_issue_pack;
pub mod wgmma_issue_unpack;
pub mod wgmma_pack_pw;
pub mod wgmma_queue;
pub mod wgmma_reg_model;
pub mod wgmma_registers;
pub mod wgmma_rows;
pub mod wgmma_step_acc;
pub mod wgmma_sync_model;
pub mod wgmma_tile_addr;
pub mod wgmma_tile_geom;
pub mod wgmma_wait_inv;
pub mod wgmma_wait_slots;

use super::plan_valid::*;
use super::slot_ownership::*;
use super::{WgCtx, WgEpiloguePlan, WgPlan};
use cons_wgmma_sync::*;
use dispatch::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Consumer single-thread step (`t >= 128` after prologue `BarSync`) preserves `wg_cta_inv`.
pub proof fn lemma_consumer_single_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            t,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_consumer_pc(ctx, plan, pre, g, t);
    lemma_single_pc(ctx, plan, pre, post, g, t);
    let pcs = plan.pcs;
    let pc = pre.threads[t].pc;
    if pc == pcs.split_bra_pc || pc == pcs.cons_label_pc || pc == pcs.cons_hdr_pc || pc
        == pcs.cons_cond_bra_pc || pc == pcs.cons_wait_label_pc || pc == pcs.cons_wait_bra_pc || pc
        == pcs.cons_back_bra_pc || pc == pcs.cons_exit_label_pc || pc == pcs.done_label_pc {
        cons_loop_ctrl::lemma_cons_loop_ctrl_step(ctx, plan, pre, post, g, t)
    } else if pc == pcs.cons_wait_pc {
        cons_loop_wait::lemma_cons_wait_full_step(ctx, plan, pre, post, g, t)
    } else if pc == pcs.cons_arr_empty_pc {
        cons_loop_mbar::lemma_cons_arrive_empty_step(ctx, plan, pre, post, g, t)
    } else if pc < pcs.cons_exit_label_pc {
        cons_loop_pure::lemma_cons_loop_pure_step(ctx, plan, pre, post, g, t)
    } else {
        cons_helpers::lemma_epi_pcs_after_exit(ctx, plan);
        match plan.epilogue {
            WgEpiloguePlan::GlobalStore { .. } => cons_epi_global::lemma_cons_epi_global_step(
                ctx,
                plan,
                pre,
                post,
                g,
                t,
            ),
            WgEpiloguePlan::TmaStoreS2g {
                fence_pc,
                arr_pc,
                wait_pc,
                wait_label_pc,
                wait_bra_pc,
                leader_bra_pc,
                s2g_pc,
                commit_pc,
                bulk_wait_pc,
                skip_label_pc,
                ..
            } => {
                if pc == fence_pc {
                    cons_epi_tma_sync::lemma_cons_epi_fence_step(ctx, plan, pre, g, t).1
                } else if pc == arr_pc {
                    cons_epi_tma_sync::lemma_cons_epi_arr_step(ctx, plan, pre, g, t).1
                } else if pc == wait_pc {
                    let _ = cons_epi_tma_sync::lemma_cons_epi_wait_step(ctx, plan, pre, g, t);
                    g
                } else if pc == wait_label_pc || pc == wait_bra_pc || pc == leader_bra_pc || pc
                    == skip_label_pc {
                    let _ = cons_epi_tma_sync::lemma_cons_epi_tma_ctrl_step(ctx, plan, pre, g, t);
                    g
                } else if pc == s2g_pc {
                    cons_epi_tma_s2g::lemma_cons_epi_s2g_step(ctx, plan, pre, g).1
                } else if pc == commit_pc || pc == bulk_wait_pc {
                    cons_epi_tma_s2g::lemma_cons_epi_commit_or_wait_step(
                        ctx,
                        plan,
                        pre,
                        g,
                        pc == commit_pc,
                    ).1
                } else {
                    let _ = cons_epi_tma_cvt::lemma_cons_epi_tma_pure_or_cvt(ctx, plan, pre, g, t);
                    g
                }
            },
        }
    }
}

/// Consumer matrix store at warp `w >= 4`.
///
/// The raw warp relation leaves the thread vector length unconstrained.
/// See `scope::lemma_matrix_extra_thread` for a counterexample. CTA proofs use
/// `lemma_consumer_warp_frame` with the length guaranteed by `cta_step`.
pub proof fn lemma_consumer_warp_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    w: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        cta_state_shapes(post, ctx.n_threads()),
        4 <= w && 32 * w + 32 <= ctx.n_threads(),
        exists|pc: nat|
            cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                post,
                w,
                pc,
            ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    lemma_consumer_warp_frame(ctx, plan, pre, post, g, w)
}

/// The enclosing CTA transition supplies the shape of the post-state.
pub proof fn lemma_consumer_warp_frame(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    w: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        post.threads.len() == ctx.n_threads(),
        4 <= w && 32 * w + 32 <= ctx.n_threads(),
        exists|pc: nat|
            cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                post,
                w,
                pc,
            ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_consumer_pc(ctx, plan, pre, g, 32 * w);
    let pc = choose|pc: nat| #[trigger]
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            w,
            pc,
        );
    lemma_warp_scope(ctx, pre, post, w, pc);
    if let WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } = plan.epilogue {
        let ch = choose|ch: int|
            0 <= ch < stmatrix_sites@.len() && (#[trigger] stmatrix_sites@[ch]).pc == pc;
        assert(cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            4 + (w - 4),
            stmatrix_sites@[ch].pc as nat,
        ));
        scope::lemma_matrix_shape(ctx, plan, pre, post, g, w, ch);
    }
    cons_epi_tma_stmatrix::lemma_cons_epi_stmatrix_step(ctx, plan, pre, post, g, w - 4)
}

/// Consumer warpgroup collective step (`SetMaxNReg(inc)`, `Wgmma*`, `wg >= 1`) preserves `wg_cta_inv`.
pub proof fn lemma_consumer_wg_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    wg: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        exists|pc: nat|
            cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, pc),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_consumer_pc(ctx, plan, pre, g, 128 * wg);
    let pc = choose|pc: nat| #[trigger]
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, pc);
    lemma_wg_scope(ctx, pre, post, wg, pc);
    if pc == plan.pcs.cons_inc_pc {
        lemma_cons_setmaxnreg_inc_step(ctx, plan, pre, post, g, wg)
    } else if pc == plan.pcs.cons_wgmma_fence_pc {
        lemma_cons_wgmma_fence_step(ctx, plan, pre, post, g, wg);
        g
    } else if pc == plan.pcs.cons_commit_pc {
        lemma_cons_wgmma_commit_step(ctx, plan, pre, post, g, wg)
    } else if pc == plan.pcs.cons_wgmma_wait_pc {
        cons_wgmma_wait::lemma_cons_wgmma_wait_step(ctx, plan, pre, post, g, wg)
    } else {
        lemma_issue_index(ctx, plan, pre, g, wg);
        cons_wgmma_issue::lemma_cons_wgmma_issue_step(ctx, plan, pre, post, g, wg)
    }
}

} // verus!
