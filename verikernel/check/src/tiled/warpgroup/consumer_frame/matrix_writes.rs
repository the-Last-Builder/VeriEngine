//! Publication metadata for matrix stores.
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

proof fn lemma_previous_byte(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, a: int)
    requires
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue is TmaStoreS2g,
        ({
            let lay = plan.layout;
            let epi_bar_region = plan.epilogue->TmaStoreS2g_epi_bar_region;
            let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
            let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
            let n = ctx.n_threads();
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);

            eaddr <= a < eaddr + epi_bytes
        }),
    ensures
        ({
            let lay = plan.layout;
            let epi_bar_region = plan.epilogue->TmaStoreS2g_epi_bar_region;
            let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
            let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
            let n = ctx.n_threads();
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);

            &&& !pre.smem_tma_sync.dom().contains(a)
            &&& !pre.smem_last_reads.dom().contains(a)
            &&& (pre.smem_last_write.dom().contains(a) ==> {
                let (w, clk) = pre.smem_last_write[a];
                128 <= (w as int) < n && clk <= pre.vclock[w as int][w as int] && (
                g.epi.epi_arrived[(w as int) - 128] ==> pre.barrier_phase_vclock.dom().contains(
                    (eb, 0nat),
                ) && clk <= pre.barrier_phase_vclock[(eb, 0nat)][w as int])
            })
            &&& (pre.smem_unpublished_generic.dom().contains(a) ==> {
                let o = pre.smem_unpublished_generic[a];
                128 <= (o as int) < n && !g.epi.fenced[(o as int) - 128]
                    && pre.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                    pre,
                    o as int,
                    a,
                )
            })
        }),
{
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
}

proof fn lemma_before_fence(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, ct: int)
    requires
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue is TmaStoreS2g,
        0 <= ct < plan.layout.cons_threads(),
        pre.threads[128 + ct].pc <= plan.epilogue->TmaStoreS2g_fence_pc,
    ensures
        !g.epi.fenced[ct],
{
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
}

#[verifier::rlimit(80)]
proof fn lemma_matrix_byte(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    cw: int,
    ch: int,
    a: int,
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
        ({
            let lay = plan.layout;
            let epi_bar_region = plan.epilogue->TmaStoreS2g_epi_bar_region;
            let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
            let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
            let n = ctx.n_threads();
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);

            eaddr <= a < eaddr + epi_bytes
        }),
    ensures
        ({
            let lay = plan.layout;
            let epi_bar_region = plan.epilogue->TmaStoreS2g_epi_bar_region;
            let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
            let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
            let n = ctx.n_threads();
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);

            &&& !post.smem_tma_sync.dom().contains(a)
            &&& !post.smem_last_reads.dom().contains(a)
            &&& (post.smem_last_write.dom().contains(a) ==> {
                let (w, clk) = post.smem_last_write[a];
                128 <= (w as int) < n && clk <= post.vclock[w as int][w as int] && (
                g.epi.epi_arrived[(w as int) - 128] ==> post.barrier_phase_vclock.dom().contains(
                    (eb, 0nat),
                ) && clk <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
            })
            &&& (post.smem_unpublished_generic.dom().contains(a) ==> {
                let o = post.smem_unpublished_generic[a];
                128 <= (o as int) < n && !g.epi.fenced[(o as int) - 128]
                    && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                    post,
                    o as int,
                    a,
                )
            })
        }),
{
    hide(tma_swizzle_addr);
    hide(warp_mat::footprint);
    lemma_epi_pcs_after_exit(ctx, plan);
    let leader = 128 + 32 * cw;
    let sm = plan.epilogue->TmaStoreS2g_stmatrix_sites@[ch];
    lemma_matrix_site(ctx, plan, pre, post, g, cw, ch);
    let sc = lemma_cons_epi_stmatrix_pre(ctx, plan, pre, g, cw, ch);
    assert(4 + 4 * sc.cwg + sc.warp == 4 + cw);
    lemma_epi_stmatrix_unpack(sc, pre, post, sm.addr_r, sm.vals);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
    let fp = warp_mat::footprint(r_seq);
    assert(gm == sc.geom);
    lemma_chunk_ready(ctx, plan, pre, g, cw, ch);
    lemma_previous_byte(ctx, plan, pre, g, a);
    let clk_w = vclock_join_range(pre.vclock, leader, leader + 32, ctx.n_threads())[leader] + 1;
    reveal(spec_smem_write_observed);
    assert(!post.smem_last_reads.dom().contains(a));
    if fp.contains(a) || fp.contains(a - 1) {
        let (lane, i, h) = lemma_matrix_hit(sc.geom, sc.cwg, sc.warp, sc.chunk, a);
        let (p, z) = warp_mat::matrix_coord(false, lane, i, h);
        let (row, col) = wg::d_coord(32 * sc.warp + lane, 8 * ch + 2 * i + h);
        let phys = gm.elem_phys(64 * sc.cwg + row, col);
        assert(a == phys || a == phys + 1);
        assert(warp_mat::matrix_coord(false, lane, i, h) == (p, z));
        assert(post.smem_last_write.get(phys) == Some((leader as nat, clk_w)));
        assert(post.smem_last_write.get(a) == Some((leader as nat, clk_w)));
        assert(post.smem_unpublished_generic.get(a) == Some((leader + lane) as nat));

        assert(pre.threads[leader + lane].pc == sm.pc);
        lemma_before_fence(ctx, plan, pre, g, 32 * cw + lane);
        assert(post.vclock[leader + lane][leader] == clk_w);
        assert(post.vclock[leader + lane].len() == ctx.n_threads());
        assert(post.vclock[leader][leader] == clk_w);
    } else {
        assert(post.smem.get(a) == pre.smem.get(a));
        assert(post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a));
        assert(post.smem_last_write.get(a) == pre.smem_last_write.get(a));
        assert(post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a));
        if pre.smem_last_write.dom().contains(a) {
            let (w, _) = pre.smem_last_write[a];
            assert(post.vclock[w as int][w as int] >= pre.vclock[w as int][w as int]);
            if pre.smem_unpublished_generic.dom().contains(a) {
                let o = pre.smem_unpublished_generic[a];
                assert(post.vclock[o as int][w as int] >= pre.vclock[o as int][w as int]);
            }
        }
    }
}

#[verifier::rlimit(80)]
pub proof fn lemma_matrix_writes(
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
            let epi_bar_region = plan.epilogue->TmaStoreS2g_epi_bar_region;
            let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
            let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
            let n = ctx.n_threads();
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);

            &&& (forall|a: int|
                eaddr <= a < eaddr + epi_bytes ==> !#[trigger] post.smem_tma_sync.dom().contains(a))
            &&& (forall|a: int|
                eaddr <= a < eaddr + epi_bytes ==> !#[trigger] post.smem_last_reads.dom().contains(
                    a,
                ))
            &&& (forall|a: int|
                eaddr <= a < eaddr + epi_bytes && #[trigger] post.smem_last_write.dom().contains(a)
                    ==> {
                    let (w, clk) = post.smem_last_write[a];
                    128 <= (w as int) < n && clk <= post.vclock[w as int][w as int] && (
                    g.epi.epi_arrived[(w as int) - 128]
                        ==> post.barrier_phase_vclock.dom().contains((eb, 0nat)) && clk
                        <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
                })
            &&& (forall|a: int|
                eaddr <= a < eaddr + epi_bytes
                    && #[trigger] post.smem_unpublished_generic.dom().contains(a) ==> {
                    let o = post.smem_unpublished_generic[a];
                    128 <= (o as int) < n && !g.epi.fenced[(o as int) - 128]
                        && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                        post,
                        o as int,
                        a,
                    )
                })
        }),
{
    let lay = plan.layout;
    let epi_bar_region = plan.epilogue->TmaStoreS2g_epi_bar_region;
    let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
    let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
    let n = ctx.n_threads();
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);

    assert forall|a: int|
        eaddr <= a < eaddr + epi_bytes implies !#[trigger] post.smem_tma_sync.dom().contains(a)
        && !post.smem_last_reads.dom().contains(a) && (post.smem_last_write.dom().contains(a) ==> {
        let (w, clk) = post.smem_last_write[a];
        128 <= (w as int) < n && clk <= post.vclock[w as int][w as int] && (g.epi.epi_arrived[(
        w as int) - 128] ==> post.barrier_phase_vclock.dom().contains((eb, 0nat)) && clk
            <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
    }) && (post.smem_unpublished_generic.dom().contains(a) ==> {
        let o = post.smem_unpublished_generic[a];
        128 <= (o as int) < n && !g.epi.fenced[(o as int) - 128]
            && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o as int, a)
    }) by {
        lemma_matrix_byte(ctx, plan, pre, post, g, cw, ch, a);
    }
    assert forall|a: int|
        eaddr <= a < eaddr + epi_bytes implies !#[trigger] post.smem_last_reads.dom().contains(
        a,
    ) by {
        assert(!post.smem_tma_sync.dom().contains(a));
    }
    assert forall|a: int|
        eaddr <= a < eaddr + epi_bytes && #[trigger] post.smem_last_write.dom().contains(
            a,
        ) implies {
        let (w, clk) = post.smem_last_write[a];
        128 <= (w as int) < n && clk <= post.vclock[w as int][w as int] && (g.epi.epi_arrived[(
        w as int) - 128] ==> post.barrier_phase_vclock.dom().contains((eb, 0nat)) && clk
            <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
    } by {
        assert(!post.smem_tma_sync.dom().contains(a));
    }
    assert forall|a: int|
        eaddr <= a < eaddr + epi_bytes && #[trigger] post.smem_unpublished_generic.dom().contains(
            a,
        ) implies {
        let o = post.smem_unpublished_generic[a];
        128 <= (o as int) < n && !g.epi.fenced[(o as int) - 128]
            && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o as int, a)
    } by {
        assert(!post.smem_tma_sync.dom().contains(a));
    }
}

} // verus!
