//! Ring transfers and prior matrix stores cannot overlap the next row.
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
verus! {

#[verifier::rlimit(40)]
proof fn lemma_ring_disjoint(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, r: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue is TmaStoreS2g,
        ({
            let base = region_base_addr(&ctx.l, ctx.place(), plan.layout.arena_region)->Some_0
                + wg_plan_epi_off(plan) as int;
            base <= r && r + 16 <= base + plan.epilogue->TmaStoreS2g_epi_bytes
        }),
    ensures
        smem_free_of_pending_loads(pre.pending_loads, r, 16),
        smem_free_of_pending_wgmma(pre.pending_wgmmas, r, 16),
        forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) ==> mb + 8 <= r || mb >= r + 16,
{
    lemma_cons_wg_pc_order(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    assert(smem_free_of_pending_loads(pre.pending_loads, r, 16)) by {
        reveal(wg_slots_inv);
        assert forall|i: int| 0 <= i < pre.pending_loads.len() implies !spans_overlap(
            (#[trigger] pre.pending_loads[i]).smem_addr,
            pre.pending_loads[i].total_bytes,
            r,
            16,
        ) by {
            let ld = pre.pending_loads[i];
            let si = choose|si: nat|
                #![trigger g.slots[si as int]]
                si < lay.stages as nat && match g.slots[si as int] {
                    SlotPhase::Filling { a_issued, b_issued, a_done, b_done, .. } => (a_issued
                        && !a_done && ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si)
                        && ld.total_bytes == lay.a_bytes as nat) || (b_issued && !b_done
                        && ld.smem_addr == lay.slot_b_addr(&ctx.l, ctx.place(), si)
                        && ld.total_bytes == lay.b_bytes as nat),
                    _ => false,
                };
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        }
    }
    assert(smem_free_of_pending_wgmma(pre.pending_wgmmas, r, 16)) by {
        reveal(wg_cons_inv);
        assert forall|pi: int, r0: int|
            0 <= pi < pre.pending_wgmmas.len() && (
            #[trigger] pre.pending_wgmmas[pi].smem_rows.contains(r0)) implies !spans_overlap(
            r0,
            16,
            r,
            16,
        ) by {
            let wg2 = pre.pending_wgmmas[pi].warpgroup;
            let cwg2 = (wg2 - 1) as int;
            let _ = g.wgmma_k[cwg2];
            super::cons_wgmma_sync::lemma_filter_elem_in_seq(
                pre.pending_wgmmas,
                |pw: PendingWgmma| pw.warpgroup == wg2,
                pi,
            );
            let pws = pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg2);
            let idx = choose|idx: int|
                0 <= idx < pws.len() && (#[trigger] pws[idx]) == pre.pending_wgmmas[pi];
            assert(0 <= cwg2 < lay.cons_wgs && g.wgmma_k[cwg2] == pws.len());
            assert(pws[idx].smem_rows.contains(r0));
            let si = g.cons_iter[128 * cwg2] % (lay.stages as nat);
            lemma_mod_bound(g.cons_iter[128 * cwg2] as int, lay.stages as int);
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        }
    }
    assert forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) implies mb + 8 <= r || mb >= r
        + 16 by {
        if exists|si: nat|
            si < lay.stages as nat && (mb == lay.full_bar_addr(&ctx.l, ctx.place(), si) || mb
                == lay.empty_bar_addr(&ctx.l, ctx.place(), si)) {
            let si = choose|si: nat|
                si < lay.stages as nat && (mb == lay.full_bar_addr(&ctx.l, ctx.place(), si) || mb
                    == lay.empty_bar_addr(&ctx.l, ctx.place(), si));
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        }
    }
}

#[verifier::rlimit(40)]
proof fn lemma_empty_byte(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    cw: int,
    ch: int,
    p: int,
    a: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue is TmaStoreS2g,
        0 <= cw < 4 * (plan.layout.cons_wgs as int),
        0 <= ch < plan.layout.tile_n / 16,
        0 <= p < 32,
        g.epi.warps_done[cw] == ch,
        ({
            let lay = plan.layout;
            let gm = WgEpiGeom {
                epi_base: region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0
                    + wg_plan_epi_off(plan) as int,
                cons_wgs: lay.cons_wgs as int,
                tile_n: lay.tile_n as int,
                sw: plan.epilogue->TmaStoreS2g_epi_swizzle,
            };
            let r = gm.stmatrix_row(cw / 4, cw % 4, ch, p);
            r <= a < r + 16
        }),
    ensures
        !pre.smem_tma_sync.dom().contains(a),
        !pre.smem_last_reads.dom().contains(a),
        !pre.smem_last_write.dom().contains(a),
{
    hide(tma_swizzle_addr);
    lemma_cons_wg_pc_order(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let cwg = cw / 4;
    let warp = cw % 4;
    let lay = plan.layout;
    let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
    let r = gm.stmatrix_row(cwg, warp, ch, p);
    reveal(wg_cta_inv);
    let col8 = (a - r) / 2;
    let (lane, i, h) = warp_mat::matrix_slot(false, p, col8);
    lemma_matrix_address(gm, cwg, warp, ch, p, col8);
    let ai = 8 * ch + 2 * i + h;
    let (wg_row, col) = wg::d_coord(32 * warp + lane, ai);
    let r_loc = 64 * cwg + wg_row;
    let phys = gm.elem_phys(r_loc, col);
    assert(phys == r + 2 * col8 && (a == phys || a == phys + 1) && r_loc / 16 == cw && col / 16
        == ch);
    reveal(wg_epi_inv);
    reveal(wg_prologue_inv);
    assert(phys == tma_swizzle_addr(
        gm.epi_base + (r_loc * (lay.tile_n as int) + col) * 2,
        epi_swizzle,
    ));
    assert(g.epi.warps_done[r_loc / 16] == ch && 0 <= r_loc < lay.tile_m && 0 <= col < lay.tile_n);
    assert(!pre.smem_last_write.dom().contains(phys) && !pre.smem_last_write.dom().contains(
        phys + 1,
    ));
    assert(!pre.smem_tma_sync.dom().contains(a) && !pre.smem_last_reads.dom().contains(a)
        && !pre.smem_last_write.dom().contains(a));

}

#[verifier::rlimit(40)]
pub proof fn lemma_stmatrix_memory(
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
        g.epi.warps_done[cw] == ch as nat,
        pre.pending_stores.len() == 0,
    ensures
        ({
            let lay = plan.layout;
            let gm = WgEpiGeom {
                epi_base: region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0
                    + wg_plan_epi_off(plan) as int,
                cons_wgs: lay.cons_wgs as int,
                tile_n: lay.tile_n as int,
                sw: plan.epilogue->TmaStoreS2g_epi_swizzle,
            };
            let cwg = cw / 4;
            let warp = cw % 4;
            let leader = 128 + 32 * cw;
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, ctx.n_threads());
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            forall|p: int|
                0 <= p < 32 ==> {
                    let r = #[trigger] gm.stmatrix_row(cwg, warp, ch, p);
                    &&& smem_free_of_pending_loads(pre.pending_loads, r, 16)
                    &&& smem_free_of_unread_stores(pre.pending_stores, r, 16)
                    &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, r, 16)
                    &&& (forall|a: int|
                        r <= a < r + 16 ==> #[trigger] smem_byte_writable(
                            vc_w,
                            acq_w,
                            pre,
                            a,
                            false,
                        ))
                }
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let cwg = cw / 4;
    let warp = cw % 4;
    let leader = 128 + 32 * cw;
    let lay = plan.layout;
    let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
    assert(ch < gm.tile_n / 16) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    reveal(wg_cta_inv);
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, ctx.n_threads());
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    assert forall|p: int| 0 <= p < 32 implies {
        let r = #[trigger] gm.stmatrix_row(cwg, warp, ch, p);
        &&& smem_free_of_pending_loads(pre.pending_loads, r, 16)
        &&& smem_free_of_unread_stores(pre.pending_stores, r, 16)
        &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, r, 16)
        &&& (forall|a: int|
            r <= a < r + 16 ==> #[trigger] smem_byte_writable(vc_w, acq_w, pre, a, false))
    } by {
        let r = gm.stmatrix_row(cwg, warp, ch, p);
        lemma_matrix_address(gm, cwg, warp, ch, p, 0);
        lemma_ring_disjoint(ctx, plan, pre, g, r);
        assert forall|a: int| r <= a < r + 16 implies #[trigger] smem_byte_writable(
            vc_w,
            acq_w,
            pre,
            a,
            false,
        ) by {
            lemma_empty_byte(ctx, plan, pre, g, cw, ch, p, a);
            assert forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) implies !(mb <= a < mb
                + 8) by {}
        }
    }
}

} // verus!
