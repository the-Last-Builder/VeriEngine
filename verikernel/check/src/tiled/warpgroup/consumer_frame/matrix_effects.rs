//! Shared-memory cells and nonparticipating lanes of a matrix store.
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
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::matrix_inputs::*;
use super::matrix_site::*;
verus! {

#[verifier::rlimit(80)]
pub proof fn lemma_matrix_frame(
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
            let g2 = WgGhost {
                epi: EpiGhost { warps_done: g.epi.warps_done.update(cw, (ch + 1) as nat), ..g.epi },
                ..g
            };
            cons_epi_frame_ok(ctx, plan, pre, post, g, g2)
        }),
{
    hide(tma_swizzle_addr);
    hide(warp_mat::footprint);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let leader = 128 + 32 * cw;
    let (epi_bar_region, epi_off, epi_bytes, epi_swizzle, stmatrix_sites) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            stmatrix_sites,
            ..
        } => (epi_bar_region, epi_off, epi_bytes, epi_swizzle, stmatrix_sites@),
        _ => (0u32, 0u32, 0u32, verikernel_model::launch::SwizzleKind::Linear, Seq::empty()),
    };
    let sm = stmatrix_sites[ch];
    lemma_matrix_site(ctx, plan, pre, post, g, cw, ch);
    let sc = lemma_cons_epi_stmatrix_pre(ctx, plan, pre, g, cw, ch);
    assert(4 + 4 * sc.cwg + sc.warp == 4 + cw);
    lemma_epi_stmatrix_unpack(sc, pre, post, sm.addr_r, sm.vals);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
    let fp = warp_mat::footprint(r_seq);
    let g2 = WgGhost {
        epi: EpiGhost { warps_done: g.epi.warps_done.update(cw, (ch + 1) as nat), ..g.epi },
        ..g
    };
    assert forall|t: int| 0 <= t < ctx.n_threads() implies #[trigger] post.threads[t]
        == pre.threads[t] || post.threads[t] == spec_with_pc(
        pre.threads[t],
        pre.threads[t].pc + 1,
    ) by {
        if leader <= t < leader + 32 {
            assert(post.threads[leader + (t - leader)] == spec_with_pc(
                pre.threads[t],
                sm.pc as nat + 1,
            ));
        }
    }
    assert(cta_threads_well_formed(post)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        lemma_wg_pc_advance_wf(pre, post, ctx.n_threads());
    }
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        reveal(WgSymFile::matches_thread);
        assert forall|si: nat| si < lay.stages implies {
            let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            &&& post.barriers[fm] == pre.barriers[fm] && post.barriers[em] == pre.barriers[em]
            &&& (forall|ep: nat| #[trigger]
                post.barrier_phase_vclock.get((em, ep)) == pre.barrier_phase_vclock.get((em, ep))
                    && post.barrier_phase_tma.get((em, ep)) == pre.barrier_phase_tma.get((em, ep)))
            &&& (forall|ct: int|
                0 <= ct < lay.cons_threads() ==> (#[trigger] post.consumer_cursor[128 + ct]).get(fm)
                    == pre.consumer_cursor[128 + ct].get(fm))
            &&& (forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) ==> {
                    &&& (#[trigger] post.smem.get(a)) == pre.smem.get(a)
                    &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                    &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                    &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                    &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                    &&& post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
                })
        } by {
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            assert forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
                lay.b_bytes as int)) implies {
                &&& (#[trigger] post.smem.get(a)) == pre.smem.get(a)
                &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                &&& post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
            } by {
                if fp.contains(a) || fp.contains(a - 1) {
                    lemma_matrix_hit(gm, sc.cwg, sc.warp, ch, a);
                    assert(false);
                }
                assert(!fp.contains(a) && !fp.contains(a - 1));
            }
        }
        assert forall|ct: int| 0 <= ct < lay.cons_threads() implies (#[trigger] post.threads[128
            + ct]).pc == pre.threads[128 + ct].pc || plan.sym_at@[post.threads[128
            + ct].pc as int].matches_thread(
            wg_eval_env(ctx, plan, 128 + ct, lay.trips()),
            post.threads[128 + ct],
        ) by {
            let u = 128 + ct;
            if leader <= u < leader + 32 {
                assert(pre.threads[leader + (u - leader)].pc == sm.pc);
                assert(g.cons_iter[ct] == lay.trips());
            }
        }
        assert forall|cwg2: int|
            0 <= cwg2 < lay.cons_wgs as int && pcs.cons_wgmma_fence_pc < pre.threads[128 * (1
                + cwg2)].pc <= pcs.cons_wgmma_wait_pc implies #[trigger] post.wgmma_unfenced_f[1
            + cwg2] == pre.wgmma_unfenced_f[1 + cwg2] by {
            if cwg2 == sc.cwg {
                super::cons_inv_intro::lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg2);
                if g.wgmma_k[cwg2] < lay.k_steps as nat {
                    let _ = pcs.cons_wgmma_pcs@[g.wgmma_k[cwg2] as int];
                }
                assert(pre.threads[leader + 0].pc == sm.pc as nat && 128 * (1 + cwg2) + 32 * sc.warp
                    == leader);
            }
        }
    }
}

} // verus!
