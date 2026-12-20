//! Lanes and chunk counters after a collective matrix store.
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

#[verifier::rlimit(40)]
pub proof fn lemma_matrix_metadata(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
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
        cta_state_shapes(post, ctx.n_threads()),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } && 0 <= ch
            < stmatrix_sites@.len() && cta_step_warp(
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
        post.barriers == pre.barriers,
        post.events == pre.events,
        post.pending_stores == pre.pending_stores,
        post.global_ideal == pre.global_ideal,
        post.consumer_cursor == pre.consumer_cursor,
        post.packed_regs == pre.packed_regs,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.next_bulk_group == pre.next_bulk_group,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> #[trigger] post.threads[t] == (if 128 + 32 * cw <= t < 128
                + 32 * cw + 32 {
                spec_with_pc(
                    pre.threads[t],
                    plan.epilogue->TmaStoreS2g_stmatrix_sites@[ch].pc as nat + 1,
                )
            } else {
                pre.threads[t]
            }),
        forall|u: int, r: int|
            0 <= u < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> post.vclock[u][r]
                >= pre.vclock[u][r],
{
    let sm = plan.epilogue->TmaStoreS2g_stmatrix_sites@[ch];
    lemma_matrix_site(ctx, plan, pre, post, g, cw, ch);
    let sc = lemma_cons_epi_stmatrix_pre(ctx, plan, pre, g, cw, ch);
    assert(4 + 4 * sc.cwg + sc.warp == 4 + cw);
    lemma_epi_stmatrix_unpack(sc, pre, post, sm.addr_r, sm.vals);
}

#[verifier::rlimit(80)]
pub proof fn lemma_matrix_threads(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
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
        cta_state_shapes(post, ctx.n_threads()),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } && 0 <= ch
            < stmatrix_sites@.len() && cta_step_warp(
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
        ({
            let lay = plan.layout;
            let stmatrix_sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
            let g2 = WgGhost {
                epi: EpiGhost { warps_done: g.epi.warps_done.update(cw, (ch + 1) as nat), ..g.epi },
                ..g
            };

            &&& (forall|cw2: int|
                0 <= cw2 < 4 * lay.cons_wgs ==> {
                    let wd = #[trigger] g2.epi.warps_done[cw2];
                    &&& wd <= stmatrix_sites.len()
                    &&& (forall|lane: int, ch2: int|
                        0 <= lane < 32 && 0 <= ch2 < stmatrix_sites.len() ==> (ch2 < wd <==> (
                        #[trigger] post.threads[128 + 32 * cw2 + lane]).pc > (
                        #[trigger] stmatrix_sites[ch2]).pc))
                })
            &&& (forall|ct: int|
                #![trigger post.threads[128+ct]]
                0 <= ct < lay.cons_threads() ==> wg_epi_tma_thread_ok(ctx, plan, post, g2, ct))
        }),
{
    hide(wg_out_bytes_ok);
    lemma_epi_pcs_after_exit(ctx, plan);
    lemma_matrix_site(ctx, plan, pre, post, g, cw, ch);
    lemma_matrix_metadata(ctx, plan, pre, post, g, cw, ch);
    let lay = plan.layout;
    let leader = 128 + 32 * cw;
    let stmatrix_sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
    let sm = stmatrix_sites[ch];
    let g2 = WgGhost {
        epi: EpiGhost { warps_done: g.epi.warps_done.update(cw, (ch + 1) as nat), ..g.epi },
        ..g
    };
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
    assert forall|cw2: int| 0 <= cw2 < 4 * (lay.cons_wgs as int) implies {
        let wd = #[trigger] g2.epi.warps_done[cw2];
        &&& wd <= stmatrix_sites.len()
        &&& (forall|lane: int, ch2: int|
            0 <= lane < 32 && 0 <= ch2 < stmatrix_sites.len() ==> (ch2 < wd <==> (
            #[trigger] post.threads[128 + 32 * cw2 + lane]).pc > (
            #[trigger] stmatrix_sites[ch2]).pc))
    } by {
        if cw2 == cw {
            assert forall|lane: int, ch2: int|
                0 <= lane < 32 && 0 <= ch2 < stmatrix_sites.len() implies (ch2 < ch + 1 <==> (
            #[trigger] post.threads[128 + 32 * cw2 + lane]).pc > (
            #[trigger] stmatrix_sites[ch2]).pc) by {
                if ch2 < ch {
                    lemma_stmatrix_sites_strict(stmatrix_sites, ch2, ch);
                } else if ch2 > ch {
                    lemma_stmatrix_sites_strict(stmatrix_sites, ch, ch2);
                }
            }
        } else {
            assert(g.epi.warps_done[cw2] <= stmatrix_sites.len());
            assert forall|lane: int, ch2: int|
                0 <= lane < 32 && 0 <= ch2 < stmatrix_sites.len() implies (ch2
                < g.epi.warps_done[cw2] <==> (#[trigger] post.threads[128 + 32 * cw2 + lane]).pc > (
            #[trigger] stmatrix_sites[ch2]).pc) by {
                assert(post.threads[128 + 32 * cw2 + lane] == pre.threads[128 + 32 * cw2 + lane]);
            }
        }
    }
    assert forall|ct: int|
        #![trigger post.threads[128 + ct]]
        0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(ctx, plan, post, g2, ct) by {
        let t = 128 + ct;
        if leader <= t < leader + 32 {
            assert(pre.threads[leader + (t - leader)].pc == sm.pc);
            assert(plan.sym_at@[post.threads[t].pc as int]
                == plan.sym_at@[pre.threads[t].pc as int]);
            assert(post.threads[t].r == pre.threads[t].r);
        } else {
            assert(post.threads[t] == pre.threads[t]);
        }
        assert(wg_epi_tma_thread_ok(ctx, plan, pre, g, ct));
    }
}

} // verus!
