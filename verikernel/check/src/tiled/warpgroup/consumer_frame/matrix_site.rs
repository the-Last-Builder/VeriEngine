//! Locate the matrix instruction and the source of each byte it writes.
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
verus! {

pub proof fn lemma_matrix_site(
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
            let stmatrix_sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
            let sm = stmatrix_sites[ch];
            let leader = 128 + 32 * cw;
            &&& cta_state_shapes(pre, ctx.n_threads())
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] pre.threads[leader + lane]).pc == sm.pc)
            &&& (forall|k: int|
                0 < k < stmatrix_sites.len() ==> stmatrix_sites[k - 1].pc < (
                #[trigger] stmatrix_sites[k]).pc)
            &&& plan.sym_at@[sm.pc as int + 1] == plan.sym_at@[sm.pc as int]
            &&& (forall|j: int|
                0 <= j < 4 ==> (sm.vals[j].id as int) < plan.sym_at@[sm.pc as int].r.len()
                    && plan.sym_at@[sm.pc as int].r[sm.vals[j].id as int] == WgSymU32::PackedBf16 {
                    lo_acc: (8 * ch + 2 * j) as u32,
                    hi_acc: (8 * ch + 2 * j + 1) as u32,
                })
            &&& ch < plan.layout.tile_n / 16
        }),
{
    let stmatrix_sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
    let sm = stmatrix_sites[ch];
    let leader = 128 + 32 * cw;
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    assert(forall|k: int|
        0 < k < stmatrix_sites.len() ==> stmatrix_sites[k - 1].pc < (
        #[trigger] stmatrix_sites[k]).pc) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()) && (
    forall|lane: int|
        0 <= lane < 32 ==> (#[trigger] pre.threads[leader + lane]).pc == sm.pc as nat)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(cta_step_warp);
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] pre.threads[leader + lane]).pc
            == sm.pc as nat by {
            assert(pre.threads.subrange(leader, leader + 32)[lane] == pre.threads[leader + lane]);
        }
    }
    assert(plan.sym_at@[sm.pc as int + 1] == plan.sym_at@[sm.pc as int] && (forall|j: int|
        0 <= j < 4 ==> (sm.vals[j].id as int) < plan.sym_at@[sm.pc as int].r.len()
            && plan.sym_at@[sm.pc as int].r[sm.vals[j].id as int] == WgSymU32::PackedBf16 {
            lo_acc: (8 * ch + 2 * j) as u32,
            hi_acc: (8 * ch + 2 * j + 1) as u32,
        })) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
        let _ = stmatrix_sites[ch];
    }
    assert(ch < gm.tile_n / 16) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
}

pub proof fn lemma_matrix_hit(gm: WgEpiGeom, cwg: int, warp: int, ch: int, a: int) -> (res: (
    int,
    int,
    int,
))
    requires
        gm.valid(),
        0 <= cwg < gm.cons_wgs,
        0 <= warp < 4,
        0 <= ch < gm.tile_n / 16,
        ({
            let r = Seq::new(32, |p: int| gm.stmatrix_row(cwg, warp, ch, p));
            let fp = warp_mat::footprint(r);
            fp.contains(a) || fp.contains(a - 1)
        }),
    ensures
        ({
            let (lane, i, h) = res;
            let (p, z) = warp_mat::matrix_coord(false, lane, i, h);
            let (rr, col) = wg::d_coord(32 * warp + lane, 8 * ch + 2 * i + h);
            let phys = gm.elem_phys(64 * cwg + rr, col);
            &&& 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 && (a == phys || a == phys + 1)
            &&& gm.epi_base <= a < gm.epi_base + gm.epi_bytes()
        }),
{
    hide(tma_swizzle_addr);
    let r = Seq::new(32, |p: int| gm.stmatrix_row(cwg, warp, ch, p));
    let fp = warp_mat::footprint(r);
    let b = if fp.contains(a) {
        a
    } else {
        a - 1
    };
    let p = choose|p: int| #[trigger] warp_mat::in_row(r, p, b);
    let z = (b - r[p]) / 2;
    lemma_matrix_address(gm, cwg, warp, ch, p, z);
    assert(r[p] % 16 == 0 && b % 2 == 0);
    assert(r[p] + 2 * z == b);
    warp_mat::matrix_slot(false, p, z)
}

pub proof fn lemma_matrix_miss(gm: WgEpiGeom, cwg: int, warp: int, ch: int, row: int, col: int)
    requires
        gm.valid(),
        0 <= cwg < gm.cons_wgs,
        0 <= warp < 4,
        0 <= ch < gm.tile_n / 16,
        0 <= row < gm.tile_m(),
        0 <= col < gm.tile_n,
        row / 16 != 4 * cwg + warp || col / 16 != ch,
    ensures
        ({
            let r = Seq::new(32, |p: int| gm.stmatrix_row(cwg, warp, ch, p));
            let fp = warp_mat::footprint(r);
            let phys = gm.elem_phys(row, col);
            !fp.contains(phys) && !fp.contains(phys - 1) && !fp.contains(phys + 1)
        }),
{
    hide(tma_swizzle_addr);
    let (cwg2, warp2, ch2, lane, i, h) = lemma_epi_cell_owner(gm, row, col);
    let (p, z) = warp_mat::matrix_coord(false, lane, i, h);
    let phys = gm.elem_phys(row, col);
    let r = Seq::new(32, |p: int| gm.stmatrix_row(cwg, warp, ch, p));
    let fp = warp_mat::footprint(r);
    lemma_matrix_address(gm, cwg2, warp2, ch2, p, z);
    assert(gm.stmatrix_row(cwg2, warp2, ch2, p) % 16 == 0);
    assert(phys % 2 == 0);
    if fp.contains(phys) || fp.contains(phys - 1) || fp.contains(phys + 1) {
        let b = if fp.contains(phys) {
            phys
        } else if fp.contains(phys - 1) {
            phys - 1
        } else {
            phys + 1
        };
        let p0 = choose|p0: int| #[trigger] warp_mat::in_row(r, p0, b);
        lemma_stmatrix_rows_disjoint(gm, (cwg2, warp2, ch2, p), (cwg, warp, ch, p0));
    }
}

} // verus!
