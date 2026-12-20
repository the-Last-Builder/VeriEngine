//! Consumer `TmaStoreS2g` epilogue `StMatrixX4B16` warp-collective step preservation &
//! existence (`w = 4 + cw`, `<= 6` args/fn, plus shared `lemma_wg_epi_geom_valid`).
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_epi_intro::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_geom::*;
use super::epi_stmatrix_cells::*;
use super::epi_stmatrix_exists::*;
use super::epi_stmatrix_step::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_inv::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::matrix::SharedRange;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::matrix_inputs::*;
use super::matrix_site::*;
verus! {

/// Existence of `cta_step_warp` for consumer warp `w = 4 + cw` at `stmatrix_sites[ch].pc`.
pub proof fn lemma_cons_epi_stmatrix_exists(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    cw: int,
    ch: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        0 <= cw < 4 * (plan.layout.cons_wgs as int),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } && 0 <= ch
            < stmatrix_sites@.len() && forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[128 + 32 * cw + lane]).pc
                == stmatrix_sites@[ch].pc as nat,
    ensures
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } && exists|
            post: CtaState,
        |
            cta_state_shapes(post, ctx.n_threads()) && #[trigger] cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                post,
                4 + cw,
                stmatrix_sites@[ch].pc as nat,
            ),
{
    let sc = lemma_cons_epi_stmatrix_pre(ctx, plan, pre, g, cw, ch);
    match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } => {
            let sm = stmatrix_sites@[ch];
            assert(4 + 4 * sc.cwg + sc.warp == 4 + cw);
            let _ = lemma_epi_stmatrix_exists(sc, pre, sm.addr_r, sm.vals);
        },
        _ => {},
    }
}

/// Preservation of `wg_cta_inv` across consumer warp `w = 4 + cw`'s `StMatrixX4B16` step at chunk `ch`.
#[verifier::rlimit(80)]
pub proof fn lemma_cons_epi_stmatrix_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    cw: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        0 <= cw < 4 * (plan.layout.cons_wgs as int),
        cta_state_shapes(post, ctx.n_threads()),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } && exists|ch: int|
            0 <= ch < stmatrix_sites@.len() && #[trigger] cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                post,
                4 + cw,
                stmatrix_sites@[ch].pc as nat,
            ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    hide(wg_out_bytes_ok);
    hide(tma_swizzle_addr);

    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let leader = 128 + 32 * cw;
    let stmatrix_sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
    let ch = choose|ch: int|
        0 <= ch < stmatrix_sites.len() && #[trigger] cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            4 + cw,
            stmatrix_sites[ch].pc as nat,
        );
    let sm = stmatrix_sites[ch];
    lemma_matrix_site(ctx, plan, pre, post, g, cw, ch);
    super::matrix_threads::lemma_matrix_metadata(ctx, plan, pre, post, g, cw, ch);
    let g2 = WgGhost {
        epi: EpiGhost { warps_done: g.epi.warps_done.update(cw, (ch + 1) as nat), ..g.epi },
        ..g
    };
    super::matrix_effects::lemma_matrix_frame(ctx, plan, pre, post, g, cw, ch);
    lemma_chunk_ready(ctx, plan, pre, g, cw, ch);

    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        super::matrix_threads::lemma_matrix_threads(ctx, plan, pre, post, g, cw, ch);
        let ep = plan.epilogue;
        if cw == 0 {
            assert(pre.threads[leader + 0].pc == sm.pc);
            assert(post.threads[128].pc == sm.pc + 1);
        } else {
            assert(post.threads[128] == pre.threads[128]);
        }
        assert(post.threads[128].pc <= ep->TmaStoreS2g_wait_bra_pc);
        super::epi_memory::lemma_epi_queue_frame(ctx, plan, pre, post, g);
        super::matrix_writes::lemma_matrix_writes(ctx, plan, pre, post, g, cw, ch);
        super::matrix_cells::lemma_matrix_cells(ctx, plan, pre, post, g, cw, ch);
        lemma_wg_epi_tma_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    g2
}

} // verus!
