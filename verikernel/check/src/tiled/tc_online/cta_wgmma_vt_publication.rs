//! Tile publication during the transpose.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Only cells in the current tile become visible to all lanes of the storing warp.
pub(super) proof fn lemma_vt_tile_publication(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    pos: (int, int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= pos.0 < (ctx.n_threads() / 32) as int && 0 <= pos.1 < tc_vt_spw(ctx.geo()) && 0
            <= pos.2 < 4,
        tc_inv_shapes(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        tc_hopper_vt_ok(ctx, pre, g),
        ctx.plan.lp.vt_start_pc as nat <= pre.threads[0].pc <= ctx.plan.lp.vt_bar_post_pc as nat,
        g.vt.warps_done[pos.0] == (pos.1 * 4 + pos.2) as nat,
        g2.vt == (TcVtGhost {
            warps_done: g.vt.warps_done.update(pos.0, (g.vt.warps_done[pos.0] + 1) as nat),
            ..g.vt
        }),
        forall|l: int| 0 <= l < 32 ==> !#[trigger] g.vt.fenced[32 * pos.0 + l],
        forall|t: int, u: int|
            0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u]
                >= pre.vclock[t][u],
        forall|d: int, j2: int|
            0 <= d < ctx.geo().feat_dim as int && 0 <= j2 < 64 ==> {
                let phys = #[trigger] tc_swz_half_addr(ctx.vt_base(), d, j2);
                if d / 16 == tc_vt_spw(ctx.geo()) * pos.0 + pos.1 && j2 / 16 == pos.2 {
                    forall|l: int|
                        #![trigger spec_smem_write_observed(post, 32 * pos.0 + l, phys)]
                        #![trigger spec_smem_write_observed(post, 32 * pos.0 + l, phys + 1)]
                        0 <= l < 32 ==> spec_smem_write_observed(post, 32 * pos.0 + l, phys)
                            && spec_smem_write_observed(post, 32 * pos.0 + l, phys + 1)
                } else {
                    &&& post.smem_last_write.get(phys) == pre.smem_last_write.get(phys)
                    &&& post.smem_last_write.get(phys + 1) == pre.smem_last_write.get(phys + 1)
                    &&& post.smem_unpublished_generic.get(phys) == pre.smem_unpublished_generic.get(
                        phys,
                    )
                    &&& post.smem_unpublished_generic.get(phys + 1)
                        == pre.smem_unpublished_generic.get(phys + 1)
                }
            },
    ensures
        forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < ctx.geo().feat_dim as int && 0 <= j < 64 ==> vt_unpub_cell_ok(
                ctx,
                post,
                g2,
                d,
                j,
            ),
{
    hide(tc_swz_half_addr);
    hide(tc_vt_warp_epoch_of);
    hide(tc_vt_strip_lane_ok);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_pcs_order(ctx);
    let (gw, sl, j) = pos;
    let strip = tc_vt_spw(ctx.geo()) * gw + sl;
    let n = ctx.n_threads();
    reveal(tc_inv_shapes);
    assert forall|d: int, j2: int|
        #![trigger tc_swz_half_addr(ctx.vt_base(), d, j2)]
        0 <= d < ctx.geo().feat_dim as int && 0 <= j2 < 64 implies vt_unpub_cell_ok(
        ctx,
        post,
        g2,
        d,
        j2,
    ) by {
        let phys = tc_swz_half_addr(ctx.vt_base(), d, j2);
        let gw2 = (d / 16) / tc_vt_spw(ctx.geo());
        let ord = ((d / 16) % tc_vt_spw(ctx.geo())) * 4 + j2 / 16;
        assert(0 <= gw2 < n / 32);
        if d / 16 == strip && j2 / 16 == j {
            assert(gw2 == gw && ord + 1 == g2.vt.warps_done[gw2]);
            assert forall|l: int| 0 <= l < 32 implies !#[trigger] g2.vt.fenced[32 * gw2 + l] by {}
        } else {
            super::cta_wgmma_inv_frame::lemma_frame_vt_unpub_cell(ctx, pre, post, g, g, (d, j2));
            assert((ord < g.vt.warps_done[gw2]) == (ord < g2.vt.warps_done[gw2]));
        }
    }
}

} // verus!
