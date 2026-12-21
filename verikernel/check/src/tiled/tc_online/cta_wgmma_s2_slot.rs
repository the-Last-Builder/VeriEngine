//! Packed Stage-2 input register correspondence.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::fragments::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_a_inverse(row: int, k: int)
    requires
        0 <= row < 64,
        0 <= k < 16,
    ensures
        ({
            let (u, j, h) = wg::a_slot(row, k);
            0 <= u < 128 && 0 <= j < 4 && 0 <= h < 2 && wg::a_coord(u, j, h) == (row, k)
        }),
{
    let (u, j, h) = wg::a_slot(row, k);
    let (lane, r, b) = a_slot(row % 16, k);
    assert(0 <= lane < 32 && u / 32 == row / 16 && u % 32 == lane);
    assert(lane / 4 == (row % 16) % 8 && lane % 4 == (k % 8) / 2);
    assert(j % 2 == (row % 16) / 8 && j / 2 == k / 8);
    assert(a_coord(lane, r, b) == (row % 16, k));
}

proof fn lemma_a_forward(ctx: TcCtaCtx, wg: int, kb: int, u: int, j: int, h: int)
    requires
        0 <= u < 128,
        0 <= j < 4,
        0 <= h < 2,
    ensures
        ({
            let si = 2 * (4 * kb + j) + h;
            &&& tc_o_row(ctx, 128 * wg + u, si) == ctx.q_cta_row0() + 64 * wg + wg::a_coord(
                u,
                j,
                h,
            ).0
            &&& tc_s_col(ctx, 128 * wg + u, si) == 16 * kb + wg::a_coord(u, j, h).1
        }),
{
    hide(TcCtaCtx::q_cta_row0);
    let si = 2 * (4 * kb + j) + h;
    assert(si / 4 == 2 * kb + j / 2 && si % 4 == 2 * (j % 2) + h && si % 2 == h);
    assert((si % 4 < 2) == (j % 2 == 0));
    assert(ctx.t_wg(128 * wg + u) == wg && ctx.t_warp(128 * wg + u) == u / 32);
    assert(ctx.t_lane(128 * wg + u) == u % 32);
}

pub(super) proof fn lemma_d_forward(ctx: TcCtaCtx, wg: int, lt: int, oi: int)
    requires
        0 <= lt < 128,
    ensures
        tc_o_row(ctx, 128 * wg + lt, oi) == ctx.q_cta_row0() + 64 * wg + wg::d_coord(lt, oi).0,
        tc_o_col(ctx, 128 * wg + lt, oi) == wg::d_coord(lt, oi).1,
{
    assert(ctx.t_wg(128 * wg + lt) == wg && ctx.t_warp(128 * wg + lt) == lt / 32);
    assert(ctx.t_lane(128 * wg + lt) == lt % 32);
    assert((oi % 4) % 2 == oi % 2);
}

pub(super) proof fn lemma_s2_slot(ctx: TcCtaCtx, wg: int, rc: (int, int))
    requires
        ctx.geo().feat_dim == 64 || ctx.geo().feat_dim == 128,
        0 <= rc.0 < 64,
        0 <= rc.1 < ctx.geo().feat_dim as int,
    ensures
        ({
            let (lt, oi) = wg::d_slot(rc.0, rc.1);
            &&& wg::d_coord(lt, oi) == rc
            &&& 0 <= lt < 128 && 0 <= oi < ctx.geo().o_reg_count() as int
            &&& tc_o_row(ctx, 128 * wg + lt, oi) == ctx.q_cta_row0() + 64 * wg + rc.0
            &&& tc_o_col(ctx, 128 * wg + lt, oi) == rc.1
        }),
{
    hide(wg::d_slot);
    hide(wg::d_coord);
    hide(tc_o_row);
    hide(tc_o_col);
    lemma_d_slot_bounds(rc.0, rc.1, ctx.geo().feat_dim);
    let (lt, oi) = wg::d_slot(rc.0, rc.1);
    lemma_d_forward(ctx, wg, lt, oi);
}

proof fn lemma_a_slot_coords(ctx: TcCtaCtx, wg: int, row: int, kb: int, k: int)
    requires
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        0 <= row < 64,
        0 <= kb < 4,
        0 <= k < 16,
    ensures
        ({
            let (u, j, h) = wg::a_slot(row, k);
            let si = 2 * (4 * kb + j) + h;
            &&& 0 <= u < 128 && 0 <= j < 4 && 0 <= h < 2
            &&& tc_o_row(ctx, 128 * wg + u, si) == ctx.q_cta_row0() + 64 * wg + row
            &&& tc_s_col(ctx, 128 * wg + u, si) == 16 * kb + k
        }),
{
    hide(wg::a_slot);
    hide(wg::a_coord);
    hide(tc_o_row);
    hide(tc_s_col);
    let (u, j, h) = wg::a_slot(row, k);
    lemma_a_inverse(row, k);
    lemma_a_forward(ctx, wg, kb, u, j, h);
}

proof fn lemma_s2_packed(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, r: int, h: int)
    requires
        ctx.geo().backend == TcBackend::Wgmma,
        ctx.geo().bc == 64,
        tc_th_loop_ok(ctx, st, g, t),
        ctx.plan.pcs.stage2_pc as nat <= st.threads[t].pc < ctx.plan.pcs.advance_pc as nat,
        0 <= r < 16,
        0 <= h < 2,
    ensures
        ({
            let src = g.th[t];
            let si = 2 * r + h;
            let mi = if si % 4 < 2 {
                src.o_tile[0].m_new_ideal
            } else {
                src.o_tile[2].m_new_ideal
            };
            let pr = ctx.plan.lp.lsc@[r];
            &&& spec_current_r(st.threads[t], pr) matches Ok(w)
            &&& bf16_half(w as u32, h) == src.p_bf16[si]
            &&& st.packed_regs[t].get((pr.id, h)) == Some(
                tc_weight_ideal(
                    ctx,
                    tc_o_row(ctx, t, si),
                    (src.iter * 64) as int + tc_s_col(ctx, t, si),
                    mi,
                ),
            )
        }),
{
    hide(tc_weight_ideal);
    hide(tc_s_col);
    hide(TcCtaCtx::row_vecs);
    hide(Samples::fold);
    let src = g.th[t];
    let w = (src.p_bf16[2 * r] as int) + 65536 * (src.p_bf16[2 * r + 1] as int);
    assert(0 <= w <= u32::MAX as int);
    assert(tc_o_row(ctx, t, 2 * r + h) == tc_o_row(ctx, t, 2 * r));
    touch(ctx.plan.lp.lsc@[r]);
    if h == 0 {
    } else {
        assert(h == 1);
    }
}

/// Maps `wg::a_slot(row_loc, k)` (`k in 0..16`) to `lsc[4*kb+j]`, `tile.p_bf16[16*kb+k]`, and `tc_weight_ideal`.
pub proof fn lemma_hopper_s2_a_slot_match(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
    rc: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        0 <= rc.0 < 64 && 0 <= rc.1 < ctx.geo().feat_dim as int,
        tc_inv_shapes(ctx, st, g),
        tc_inv_threads(ctx, st, g),
        tc_wgmma_local_inv(ctx, st, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] st.threads[128 * wg + lt]).pc == s2_issue_pc(
                ctx,
                kb,
            ) as nat,
    ensures
        ({
            let leader = 128 * wg;
            let a = s2_step_args(ctx, wg, kb);
            let (lt, oi) = wg::d_slot(rc.0, rc.1);
            let t = leader + lt;
            let row = ctx.q_cta_row0() + 64 * wg + rc.0;
            let tile = g.th[t].o_tile[oi];
            &&& 0 <= lt < 128 && 0 <= oi < ctx.geo().o_reg_count() as int
            &&& tc_o_row(ctx, t, oi) == row && tc_o_col(ctx, t, oi) == rc.1
            &&& (forall|k: int|
                0 <= k < 16 ==> {
                    let (u, j, h) = #[trigger] wg::a_slot(rc.0, k);
                    &&& 0 <= u < 128 && 0 <= j < 4 && 0 <= h < 2
                    &&& spec_current_r(st.threads[leader + u], a.a_r4[j]) matches Ok(w)
                    &&& bf16_half(w as u32, h) == tile.p_bf16[16 * kb + k]
                    &&& st.packed_regs[leader + u].get((a.a_r4[j].id, h)) == Some(
                        tc_weight_ideal(ctx, row, tile.lo + 16 * kb + k, tile.m_new_ideal),
                    )
                })
        }),
{
    hide(tc_s_col);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(wg::a_slot);
    hide(wg::d_slot);
    hide(bf16_half);
    hide(tc_th_loop_ok);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_hopper_s2_pending_ok);
    hide(TcCtaCtx::row_vecs);
    hide(tc_weight_ideal);
    hide(Samples::fold);
    hide(tc_hopper_global_ok);
    hide(tc_hopper_vt_ok);
    hide(Storage::decode);
    hide(verikernel_model::ideal::ideal_reg);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_wg_same_iter(ctx, st, g, wg, s2_issue_pc(ctx, kb) as nat);
    let leader = 128 * wg;
    let a = s2_step_args(ctx, wg, kb);
    lemma_s2_instruction(ctx, wg, kb);
    let (lt, oi) = wg::d_slot(rc.0, rc.1);
    let t = leader + lt;
    let row = ctx.q_cta_row0() + 64 * wg + rc.0;
    let tile = g.th[t].o_tile[oi];
    lemma_s2_slot(ctx, wg, rc);
    assert(tc_o_row(ctx, t, oi) == row && tc_o_col(ctx, t, oi) == rc.1);
    assert forall|v: int| 0 <= v < 128 implies #[trigger] tc_th_loop_ok(ctx, st, g, leader + v) by {
        reveal(tc_inv_threads);
        touch(st.threads[leader + v]);
    }
    assert(tile.lo == (g.th[t].iter * 64) as int) by {
        assert(tc_th_loop_ok(ctx, st, g, leader + lt));
        reveal(tc_th_loop_ok);
        touch(g.th[t].o_tile[oi]);
        touch(st.threads[leader + lt]);
    }
    assert(tc_hopper_s2_entry_ok(ctx, st, g, t)) by {
        reveal(tc_wgmma_local_inv);
        assert(tc_hopper_wg_ok(ctx, st, g, wg));
        touch(st.threads[leader + lt]);
    }
    assert forall|k: int| 0 <= k < 16 implies {
        let (u, j, h) = #[trigger] wg::a_slot(rc.0, k);
        &&& 0 <= u < 128 && 0 <= j < 4 && 0 <= h < 2
        &&& spec_current_r(st.threads[leader + u], a.a_r4[j]) matches Ok(w)
        &&& bf16_half(w as u32, h) == tile.p_bf16[16 * kb + k]
        &&& st.packed_regs[leader + u].get((a.a_r4[j].id, h)) == Some(
            tc_weight_ideal(ctx, row, tile.lo + 16 * kb + k, tile.m_new_ideal),
        )
    } by {
        let (u, j, h) = wg::a_slot(rc.0, k);
        let r = 4 * kb + j;
        let si = 2 * r + h;
        lemma_a_slot_coords(ctx, wg, rc.0, kb, k);
        lemma_s2_packed(ctx, st, g, leader + u, r, h);
        touch(st.threads[leader + u]);
        touch(st.threads[leader + lt]);
        touch(st.wg_branch_history[leader + u]);
        touch(st.wg_branch_history[leader + lt]);
        assert(a.a_r4[j] == ctx.plan.lp.lsc@[r]);
        let src = g.th[leader + u];
        let mi = if (si % 4) < 2 {
            src.o_tile[0].m_new_ideal
        } else {
            src.o_tile[2].m_new_ideal
        };
        assert(src.p_bf16[si] == tile.p_bf16[16 * kb + k] && mi == tile.m_new_ideal) by {
            reveal(tc_hopper_s2_entry_ok);
            assert(ctx.t_wg(t) == wg && src.iter == g.th[t].iter);
            touch(g.th[t].o_tile[oi]);
            touch(g.th[leader + u].p_bf16[si]);
        }
    }
}

} // verus!
