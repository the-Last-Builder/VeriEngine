//! Link a stored BF16 value to the exact contraction for its owning lane.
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
proof fn lemma_stored_half(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    cw: int,
    ch: int,
    r_loc: int,
    c_loc: int,
) -> (own: (int, int, int))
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
        r_loc / 16 == cw,
        c_loc / 16 == ch,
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
            let (lane, i, h) = own;
            let ct = 32 * cw + lane;
            let sm = plan.epilogue->TmaStoreS2g_stmatrix_sites@[ch];
            let t = 128 + ct;
            let bits = bf16_half(spec_current_r(pre.threads[t], sm.vals[i])->Ok_0 as u32, h) as int;
            &&& 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2
            &&& 0 <= ct < lay.cons_threads() && pre.threads[t].pc == sm.pc
            &&& wg_cell_coord(ctx, plan, ct, 8 * ch + 2 * i + h) == (row, col)
            &&& eaddr <= phys && phys + 2 <= eaddr + epi_bytes
            &&& post.smem.get(phys) == Some(bits % 256)
            &&& post.smem.get(phys + 1) == Some(bits / 256)
            &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                pre.packed_regs[t][(sm.vals[i].id, h)],
            )
        }),
{
    hide(tma_swizzle_addr);
    hide(bf16_half);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let leader = 128 + 32 * cw;
    let stmatrix_sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
    let sm = stmatrix_sites[ch];
    lemma_matrix_site(ctx, plan, pre, post, g, cw, ch);
    let sc = lemma_cons_epi_stmatrix_pre(ctx, plan, pre, g, cw, ch);
    assert(4 + 4 * sc.cwg + sc.warp == 4 + cw);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    assert(gm == sc.geom);
    assert(lay.tile_m == gm.tile_m());
    let (cwg2, warp2, ch2, lane, i, h) = lemma_epi_cell_owner(gm, r_loc, c_loc);
    let phys = gm.elem_phys(r_loc, c_loc);
    lemma_stmatrix_unpack_one_cell(sc, pre, post, sm.addr_r, sm.vals, lane, i, h);
    assert(r_loc / 16 == 4 * cwg2 + warp2 && c_loc / 16 == ch2);

    let ct = 32 * cw + lane;
    let word = spec_current_r(pre.threads[leader + lane], sm.vals[i])->Ok_0;
    assert(cwg2 == sc.cwg && warp2 == sc.warp);
    assert(pre.threads[128 + ct].pc == sm.pc);
    let ai = 8 * ch + 2 * i + h;
    assert(ct / 128 == cwg2 && ct % 128 == 32 * warp2 + lane);
    assert(wg::d_coord(32 * sc.warp + lane, ai) == (r_loc - 64 * sc.cwg, c_loc));
    assert(wg_cell_coord(ctx, plan, ct, ai) == (
        ctx.ctx0().coords.cta_y as int * lay.tile_m as int + r_loc,
        ctx.ctx0().coords.cta_x as int * lay.tile_n as int + c_loc,
    ));
    assert(post.smem.get(phys) == Some((bf16_half(word as u32, h) as int) % 256));
    let hbits = bf16_half(word as u32, h) as int;
    assert(post.smem.get(phys + 1) == Some(hbits / 256));
    assert(smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
        pre.packed_regs[leader + lane][(sm.vals[i].id, h)],
    ));
    (lane, i, h)
}

#[verifier::rlimit(80)]
pub(super) proof fn lemma_matrix_store(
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
        r_loc / 16 == cw,
        c_loc / 16 == ch,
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

            &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
            &&& post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1)
            &&& wg_out_bytes_ok(ctx, plan, row, col, seq![post.smem[phys], post.smem[phys + 1]])
            &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(exact_c)
        }),
{
    hide(wg_out_bytes_ok);
    hide(tma_swizzle_addr);
    hide(bf16_half);
    let (lane, i, h) = lemma_stored_half(ctx, plan, pre, post, g, cw, ch, r_loc, c_loc);
    let lay = plan.layout;
    let leader = 128 + 32 * cw;
    let ct = 32 * cw + lane;
    let sm = plan.epilogue->TmaStoreS2g_stmatrix_sites@[ch];
    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0
        + plan.epilogue->TmaStoreS2g_epi_off as int;
    let phys = tma_swizzle_addr(
        eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2,
        plan.epilogue->TmaStoreS2g_epi_swizzle,
    );
    let word = spec_current_r(pre.threads[leader + lane], sm.vals[i])->Ok_0;
    let hbits = bf16_half(word as u32, h) as int;
    super::matrix_packed::lemma_packed_cell(ctx, plan, pre, g, ct, ch, i, h);
    assert(pre.threads[128 + ct] == pre.threads[leader + lane]);
    assert(seq![post.smem[phys], post.smem[phys + 1]] =~= seq![hbits % 256, hbits / 256]);
    let row = ctx.ctx0().coords.cta_y as int * lay.tile_m as int + r_loc;
    let col = ctx.ctx0().coords.cta_x as int * lay.tile_n as int + c_loc;
    let exact = contraction_exact_cut(
        &ctx.inp,
        lay.lhs_buf as int,
        lay.rhs_buf as int,
        Seq::empty(),
        row,
        col,
        lay.k_val as nat,
    );
    assert(pre.packed_regs[leader + lane].get((sm.vals[i].id, h)) == Some(exact));
    assert(smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(exact));
    assert(wg_out_bytes_ok(ctx, plan, row, col, seq![post.smem[phys], post.smem[phys + 1]]));
}

} // verus!
