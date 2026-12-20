//! $O(|PC_C|)$ step preservation for Consumer WG `1..W` (owned by Worker B `@wg-consumer`).
pub mod cons_epi_frame;
pub mod cons_epi_global;
pub mod cons_epi_intro;
pub mod cons_epi_tma_cvt;
pub mod cons_epi_tma_stmatrix;
pub mod cons_frame_epi;
pub mod cons_frame_inv;
pub mod cons_frame_slots;
pub mod cons_helpers;
pub mod cons_inv_intro;
pub mod cons_loop_ctrl;
pub mod cons_loop_mbar;
pub mod cons_loop_pure;
pub mod cons_loop_wait;
pub mod cons_slot_intro;
pub mod cons_wgmma_cell;
pub mod cons_wgmma_issue;
pub mod cons_wgmma_sync;
pub mod cons_wgmma_wait;
pub mod epi_cvt_fence;
pub mod epi_geom;
pub mod epi_global_store;
pub mod epi_output_ok;
pub mod epi_stmatrix_cells;
pub mod epi_stmatrix_exists;
pub mod epi_stmatrix_frame;
pub mod epi_stmatrix_step;
pub mod epi_tma_issue;
pub mod epi_tma_service;
pub mod mbar_model;
pub mod pure_step_uniq;
pub mod wgmma_issue_pack;
pub mod wgmma_issue_unpack;
pub mod wgmma_pack_pw;
pub mod wgmma_queue;
pub mod wgmma_reg_model;
pub mod wgmma_step_acc;
pub mod wgmma_sync_model;
pub mod wgmma_tile_addr;
pub mod wgmma_tile_geom;

use super::plan_valid::*;
use super::slot_ownership::*;
use super::{WgCtx, WgPlan};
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
    arbitrary()
}

/// Consumer warp collective step (`StMatrixX4B16`, `w >= 4`) preserves `wg_cta_inv`.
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
    arbitrary()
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
    arbitrary()
}

} // verus!
