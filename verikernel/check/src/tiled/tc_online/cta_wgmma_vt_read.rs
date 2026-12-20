//! Read and write footprints of the transpose instructions.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_rows::*;
use super::plan_types::*;
use super::v_transpose_addr::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Every element of the selected tile is covered by the two-byte store footprint.
pub(super) proof fn lemma_vt_st_footprint(ctx: TcCtaCtx, cs: nat, strip: int, j: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        cs < ctx.geo().stages,
        0 <= strip < (ctx.geo().feat_dim / 16) as int && 0 <= j < 4,
    ensures
        ({
            let spec = hopper_vt_spec(ctx, cs, strip, j);
            let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
            let fp = warp_mat::footprint(r_st);
            let wb = fp.union(fp.map(|a: int| a + 1));
            forall|d: int, j2: int|
                0 <= d < ctx.geo().feat_dim as int && 0 <= j2 < 64 && d / 16 == strip && j2 / 16
                    == j ==> {
                    let phys = #[trigger] tc_swz_half_addr(ctx.vt_base(), d, j2);
                    wb.contains(phys) && wb.contains(phys + 1)
                }
        }),
{
    hide(tma_swizzle_addr);
    hide(tc_swz_half_addr);
    lemma_hopper_arena_disjoint(ctx);
    lemma_vt_row_bounds(ctx, cs, strip, j);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    let fp = warp_mat::footprint(r_st);
    let wb = fp.union(fp.map(|a: int| a + 1));
    assert forall|d: int, j2: int|
        0 <= d < ctx.geo().feat_dim as int && 0 <= j2 < 64 && d / 16 == strip && j2 / 16
            == j implies {
        let phys = #[trigger] tc_swz_half_addr(ctx.vt_base(), d, j2);
        wb.contains(phys) && wb.contains(phys + 1)
    } by {
        let phys = tc_swz_half_addr(ctx.vt_base(), d, j2);
        let dd = d - 16 * strip;
        let dj = j2 - 16 * j;
        let (lane, i, h) = lemma_hopper_quad_bij(true, dj, dd);
        let (p_st, c_st) = warp_mat::matrix_coord(true, lane, i, h);
        lemma_hopper_row_cell(spec, p_st, c_st);
        touch(spec.vt_addr(dd, dj));
        assert(r_st[p_st] == spec.hopper_st_row(p_st));
        assert(warp_mat::matrix_addr(r_st, true, lane, i, h) == phys);
        assert(0 <= phys < 4294967296);
        assert(warp_mat::in_row(r_st, p_st, phys));
        assert(fp.contains(phys));
        assert(fp.map(|x: int| x + 1).contains(phys + 1));
    }
}

/// Scalar/invariant projection for warp `gw` poised at `vt_ld_pc(ctx, s_loc, j)`.
pub(super) proof fn lemma_vt_ld_proj(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    s_loc_j: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < (ctx.n_threads() / 32) as int,
        0 <= s_loc_j.0 < tc_vt_spw(ctx.geo()) && 0 <= s_loc_j.1 < 4,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_barriers(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_ld_pc(
                ctx,
                s_loc_j.0,
                s_loc_j.1,
            ) as nat,
    ensures
        ({
            let (s_loc, j) = s_loc_j;
            let leader = 32 * gw;
            let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
            let iter = g.vt.iter;
            let cs = tc_c_slot(ctx.geo().stages as nat, iter);
            let ep = iter / (ctx.geo().stages as nat);
            let spec = hopper_vt_spec(ctx, cs, strip, j);
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            &&& cta_state_shapes(pre, ctx.n_threads()) && iter < ctx.num_iters()
            &&& g.q_phase is Ready
            &&& g.vt.warps_done[gw] == (s_loc * 4 + j) as nat
            &&& (match g.slots[cs as int] {
                TcSlotPhase::Readable { ep: e, iter: i, arrived } => e == ep && i == iter
                    && !arrived[leader],
                _ => false,
            })
            &&& tma_has_acquired(acq_w, ctx.full_bar_addr(cs), ep)
            &&& (forall|l: int|
                0 <= l < 32 ==> {
                    let th = #[trigger] pre.threads[leader + l];
                    &&& g.th[leader + l].iter == iter
                    &&& pre.warp_branch_history[leader + l] == pre.warp_branch_history[leader]
                    &&& spec_state_well_formed(th) && spec_state_reg_counts_match(th, &ctx.p)
                    &&& spec_current_r(th, ctx.plan.lp.lsc@[7]) == Ok(spec.hopper_ld_row(l))
                })
        }),
{
    hide(tc_vt_warp_epoch_of);
    hide(tma_swizzle_addr);
    hide(tc_hopper_wg_ok);
    hide(tc_vt_loaded_tile_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    let (s_loc, j) = s_loc_j;
    let leader = 32 * gw;
    let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
    let iter = g.vt.iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    let ep = iter / (ctx.geo().stages as nat);
    lemma_vt_matrix_lines(ctx, s_loc, j);
    touch(pre.threads[leader + 0]);
    lemma_vt_active(ctx, pre, g, leader);
    lemma_hopper_vt_spec_rows(ctx, cs, strip, j);
    assert(cta_state_shapes(pre, ctx.n_threads()) && (forall|l: int|
        0 <= l < 32 ==> {
            let th = #[trigger] pre.threads[leader + l];
            spec_state_well_formed(th) && spec_state_reg_counts_match(th, &ctx.p)
                && pre.warp_branch_history[leader + l] == tc_hist_of(
                ctx,
                g.th[leader + l].iter,
                th.pc,
                CollectiveScope::Warp,
            )
        })) by {
        reveal(tc_inv_shapes);
        assert forall|l: int| 0 <= l < 32 implies spec_state_well_formed(
            #[trigger] pre.threads[leader + l],
        ) && spec_state_reg_counts_match(pre.threads[leader + l], &ctx.p)
            && pre.warp_branch_history[leader + l] == tc_hist_of(
            ctx,
            g.th[leader + l].iter,
            pre.threads[leader + l].pc,
            CollectiveScope::Warp,
        ) by {
            touch(pre.threads[leader + l]);
        }
    }
    assert(g.vt.warps_done[gw] == (s_loc * 4 + j) as nat && (forall|l: int|
        0 <= l < 32 ==> {
            let th = #[trigger] pre.threads[leader + l];
            g.th[leader + l].iter == iter && spec_current_r(th, ctx.plan.lp.lsc@[7]) == Ok(
                hopper_vt_spec(ctx, cs, strip, j).hopper_ld_row(l),
            )
        })) by {
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[leader + 0]);
        touch(g.vt.warps_done[gw]);
        assert(tc_vt_warp_epoch_of(ctx, vt_ld_pc(ctx, s_loc, j) as nat) == (2 * (s_loc * 4
            + j)) as nat);
        assert forall|l: int| 0 <= l < 32 implies g.th[leader + l].iter == iter && spec_current_r(
            #[trigger] pre.threads[leader + l],
            ctx.plan.lp.lsc@[7],
        ) == Ok(hopper_vt_spec(ctx, cs, strip, j).hopper_ld_row(l)) by {
            touch(pre.threads[leader + l]);
            touch(vt_jtile_pc(ctx, s_loc, j));
            assert((leader + l) / 32 == gw && (leader + l) % 32 == l);
            assert(tc_vt_strip_lane_ok(ctx, pre.threads[leader + l], cs, gw, l, s_loc));
            touch(Seq::new(32, |p: int| hopper_vt_spec(ctx, cs, strip, j).hopper_ld_row(p))[l]);
        }
    }
    assert(iter < ctx.num_iters() && g.th[leader].slot_laps[cs as int] == ep + 1 && (
    match g.slots[cs as int] {
        TcSlotPhase::Readable { iter: i, arrived, .. } => i == iter && !arrived[leader],
        _ => false,
    })) by {
        reveal(tc_inv_threads);
        touch(pre.threads[leader + 0]);
        assert(tc_th_loop_ok(ctx, pre, g, leader));
    }
    assert(tma_has_acquired(pre.tma_acquired[leader], ctx.full_bar_addr(cs), ep) && (
    match g.slots[cs as int] {
        TcSlotPhase::Readable { ep: e, iter: i, .. } => e == ep && i == iter,
        _ => false,
    })) by {
        reveal(tc_inv_barriers);
        touch(g.th[leader]);
        touch(ctx.full_bar_addr(cs));
    }
    lemma_tma_acq_join_ge(pre.tma_acquired, leader, leader + 32, leader, ctx.full_bar_addr(cs), ep);
}

} // verus!
