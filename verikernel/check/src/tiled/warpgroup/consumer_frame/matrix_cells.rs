//! Output values of stored cells and preservation of all other cells.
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

proof fn lemma_previous_cell(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    r_loc: int,
    c_loc: int,
)
    requires
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue is TmaStoreS2g,
        0 <= r_loc < plan.layout.tile_m,
        0 <= c_loc < plan.layout.tile_n,
    ensures
        ({
            let lay = plan.layout;
            let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
            let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
            let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);
            let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
            let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
            let phys = tma_swizzle_addr(
                eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2,
                epi_swizzle,
            );
            let exact_c = contraction_exact_cut(
                &ctx.inp,
                lay.lhs_buf as int,
                lay.rhs_buf as int,
                Seq::empty(),
                row,
                col,
                lay.k_val as nat,
            );
            if (c_loc / 16) < g.epi.warps_done[r_loc / 16] {
                &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
                &&& pre.smem.dom().contains(phys) && pre.smem.dom().contains(phys + 1)
                &&& wg_out_bytes_ok(ctx, plan, row, col, seq![pre.smem[phys], pre.smem[phys + 1]])
                &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) == Some(exact_c)
            } else {
                !pre.smem_last_write.dom().contains(phys) && !pre.smem_last_write.dom().contains(
                    phys + 1,
                )
            }
        }),
{
    hide(wg_out_bytes_ok);
    hide(tma_swizzle_addr);
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
    let lay = plan.layout;
    let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
    let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
    let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
    let phys = tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle);
    if c_loc / 16 < g.epi.warps_done[r_loc / 16] {
        assert(pre.smem.dom().contains(phys));
    } else {
        assert(!pre.smem_last_write.dom().contains(phys));
    }
}

#[verifier::rlimit(80)]
proof fn lemma_matrix_cell(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    cw: int,
    ch: int,
    r_loc: int,
    c_loc: int,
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
        0 <= r_loc < plan.layout.tile_m,
        0 <= c_loc < plan.layout.tile_n,
    ensures
        ({
            let g2 = WgGhost {
                epi: EpiGhost { warps_done: g.epi.warps_done.update(cw, (ch + 1) as nat), ..g.epi },
                ..g
            };
            let lay = plan.layout;
            let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
            let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
            let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);
            let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
            let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
            let phys = tma_swizzle_addr(
                eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2,
                epi_swizzle,
            );
            let exact_c = contraction_exact_cut(
                &ctx.inp,
                lay.lhs_buf as int,
                lay.rhs_buf as int,
                Seq::empty(),
                row,
                col,
                lay.k_val as nat,
            );
            if (c_loc / 16) < g2.epi.warps_done[r_loc / 16] {
                &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
                &&& post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1)
                &&& wg_out_bytes_ok(ctx, plan, row, col, seq![post.smem[phys], post.smem[phys + 1]])
                &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(exact_c)
            } else {
                !post.smem_last_write.dom().contains(phys) && !post.smem_last_write.dom().contains(
                    phys + 1,
                )
            }
        }),
{
    hide(wg_out_bytes_ok);
    hide(tma_swizzle_addr);
    hide(warp_mat::footprint);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let leader = 128 + 32 * cw;
    let stmatrix_sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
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
    assert(g.epi.warps_done.len() == 4 * lay.cons_wgs) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
    }
    assert(g2.epi.warps_done[cw] == ch + 1);
    let ch2 = c_loc / 16;
    if r_loc / 16 == cw && ch2 == ch {
        super::matrix_store::lemma_matrix_store(ctx, plan, pre, post, g, cw, ch, r_loc, c_loc);
    } else {
        let phys = gm.elem_phys(r_loc, c_loc);
        assert(gm == sc.geom);
        assert(lay.tile_m == gm.tile_m());
        assert(0 <= r_loc / 16 < g.epi.warps_done.len());
        if r_loc / 16 != cw {
            assert(g2.epi.warps_done[r_loc / 16] == g.epi.warps_done[r_loc / 16]);
        } else {
            assert(g.epi.warps_done[cw] == ch);
        }
        lemma_matrix_miss(sc.geom, sc.cwg, sc.warp, sc.chunk, r_loc, c_loc);
        lemma_previous_cell(ctx, plan, pre, g, r_loc, c_loc);
        assert(!fp.contains(phys) && !fp.contains(phys - 1) && !fp.contains(phys + 1));
        assert(!fp.contains(phys + 1 - 1));
        assert(post.smem.get(phys) == pre.smem.get(phys) && post.smem.get(phys + 1) == pre.smem.get(
            phys + 1,
        ));
        assert(post.smem_ideal.get(phys) == pre.smem_ideal.get(phys));
        assert(post.smem_last_write.get(phys) == pre.smem_last_write.get(phys));
        assert(post.smem_last_write.get(phys + 1) == pre.smem_last_write.get(phys + 1));
        assert((ch2 < g.epi.warps_done[r_loc / 16]) == (ch2 < g2.epi.warps_done[r_loc / 16]));
        if ch2 < g.epi.warps_done[r_loc / 16] {
            assert(seq![post.smem[phys], post.smem[phys + 1]] =~= seq![
                pre.smem[phys],
                pre.smem[phys + 1],
            ]);
        }
    }
}

#[verifier::rlimit(40)]
pub proof fn lemma_matrix_cells(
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
            let lay = plan.layout;
            let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
            let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
            let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);
            &&& (forall|r_loc: int, c_loc: int|
                #![trigger tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle)]
                0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) ==> {
                    let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
                    let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
                    let phys = tma_swizzle_addr(
                        eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2,
                        epi_swizzle,
                    );
                    let exact_c = contraction_exact_cut(
                        &ctx.inp,
                        lay.lhs_buf as int,
                        lay.rhs_buf as int,
                        Seq::empty(),
                        row,
                        col,
                        lay.k_val as nat,
                    );
                    if (c_loc / 16) < g2.epi.warps_done[r_loc / 16] {
                        &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
                        &&& post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1)
                        &&& wg_out_bytes_ok(
                            ctx,
                            plan,
                            row,
                            col,
                            seq![post.smem[phys], post.smem[phys + 1]],
                        )
                        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(exact_c)
                    } else {
                        !post.smem_last_write.dom().contains(phys)
                            && !post.smem_last_write.dom().contains(phys + 1)
                    }
                })
        }),
{
    hide(wg_out_bytes_ok);
    hide(tma_swizzle_addr);
    let g2 = WgGhost {
        epi: EpiGhost { warps_done: g.epi.warps_done.update(cw, (ch + 1) as nat), ..g.epi },
        ..g
    };
    let lay = plan.layout;
    let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
    let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
    let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
    assert forall|r_loc: int, c_loc: int|
        #![trigger tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle)]
        0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) implies {
        let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
        let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
        let phys = tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle);
        let exact_c = contraction_exact_cut(
            &ctx.inp,
            lay.lhs_buf as int,
            lay.rhs_buf as int,
            Seq::empty(),
            row,
            col,
            lay.k_val as nat,
        );
        if (c_loc / 16) < g2.epi.warps_done[r_loc / 16] {
            &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
            &&& post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1)
            &&& wg_out_bytes_ok(ctx, plan, row, col, seq![post.smem[phys], post.smem[phys + 1]])
            &&& smem_ideal_typed(verimath_model::opspec::Storage::Bf16, post.smem_ideal, phys)
                == Some(exact_c)
        } else {
            !post.smem_last_write.dom().contains(phys) && !post.smem_last_write.dom().contains(
                phys + 1,
            )
        }
    } by {
        lemma_matrix_cell(ctx, plan, pre, post, g, cw, ch, r_loc, c_loc);
    }
}

} // verus!
