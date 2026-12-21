//! Hopper (`TcBackend::Wgmma`) Stage-2 `WgmmaMmaAsyncRsBf16` safety and
//! inductive preservation proofs (`s2_issue_pc(ctx, kb)` for `kb in 0..4`).
use super::cta_ctx::*;
use super::cta_drain_matrix_effect::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_rescaling_history::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model_rs::*;
use super::cta_wgmma_s2_ctrl::*;
use super::cta_wgmma_s2_dot::*;
pub use super::cta_wgmma_s2_pack::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_s2_update::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verimath_model::analysis::exponential_weighted::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub open spec fn s2_issued_ghost(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
) -> TcCtaGhost {
    let leader = 128 * wg;
    let o_len = ctx.geo().o_reg_count() as int;
    TcCtaGhost {
        th: Seq::new(
            ctx.n_threads(),
            |t: int|
                if leader <= t < leader + 128 {
                    TcThreadGhost {
                        o_tile: Seq::new(
                            o_len as nat,
                            |oi: int| s2_next_tile(ctx, pre, g, wg, kb, t - leader, oi),
                        ),
                        ..g.th[t]
                    }
                } else {
                    g.th[t]
                },
        ),
        ..g
    }
}

#[verifier::opaque]
pub open spec fn s2_issued_tiles(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
) -> bool {
    let leader = 128 * wg;
    let o_len = ctx.geo().o_reg_count() as int;
    let pw = post.pending_wgmmas.last();
    let g2 = s2_issued_ghost(ctx, pre, g, wg, kb);
    forall|lt: int, oi: int|
        #![trigger g2.th[leader + lt].o_tile[oi]]
        0 <= lt < 128 && 0 <= oi < o_len ==> {
            let t = leader + lt;
            let row = tc_o_row(ctx, t, oi);
            let col = tc_o_col(ctx, t, oi);
            let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
            let tile = g.th[t].o_tile[oi];
            let tile2 = g2.th[t].o_tile[oi];
            let oid = ctx.plan.regs.o_regs@[oi].id;
            let ch = (ctx.svc.wgmma_choices)(
                ctx.c,
                wg,
                pre.wgmma_ordinal[wg],
                wg::d_coord(lt, oi).0,
                wg::d_coord(lt, oi).1,
            );
            &&& s2_tile_extended(rv, g.th[t].o_acc[oi], tile, kb, ch, tile2)
            &&& pw.result_words[lt][oid] == tile2.num_words[kb + 1] as int
            &&& pw.result_ideals[lt][oid] == rv.samples().fold(
                0,
                tile2.lo + 16 * (kb + 1),
                tile2.m_new_ideal,
            ).numerator
        }
}

proof fn lemma_d_inverse(lt: int, oi: int, n: int)
    requires
        0 <= lt < 128,
        0 <= oi < n / 2,
        n == 64 || n == 128,
    ensures
        ({
            let (r, c) = wg::d_coord(lt, oi);
            0 <= r < 64 && 0 <= c < n && wg::d_slot(r, c) == (lt, oi)
        }),
{
    let (r, c) = wg::d_coord(lt, oi);
    assert(r / 16 == lt / 32 && c / 8 == oi / 4);
}

proof fn lemma_s2_issued_tiles(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s2_issue_pc(
                ctx,
                kb,
            ) as nat,
        hopper_wg_env(ctx).step_wg(pre, post, wg, s2_issue_pc(ctx, kb) as nat),
    ensures
        s2_issued_tiles(ctx, pre, post, g, wg, kb),
{
    hide(general_wgmma_tile_readable);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(Cut::point);
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(Samples::fold);
    hide(Storage::decode);
    hide(wg::d_slot);
    hide(wg::d_coord);
    hide(wg::a_slot);
    hide(resolve_bf16_dot);
    hide(wgmma_latest_pending);
    hide(quantity::sum_cuts);
    reveal(s2_issued_tiles);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_s2_instruction(ctx, wg, kb);
    let spc = s2_issue_pc(ctx, kb) as nat;
    let a = s2_step_args(ctx, wg, kb);
    let env = hopper_wg_env(ctx);
    let leader = 128 * wg;
    let n_dim = ctx.geo().feat_dim as int;
    let o_len = ctx.geo().o_reg_count() as int;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()) by {
        reveal(tc_inv_shapes);
    }
    lemma_wg_same_iter(ctx, pre, g, wg, spc);
    lemma_hopper_vt_wgmma_readable(ctx, pre, g, wg, kb);
    lemma_wg_rs_unpack(env, a, pre, post);
    let pw = post.pending_wgmmas.last();
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let g2 = s2_issued_ghost(ctx, pre, g, wg, kb);
    assert forall|lt: int, oi: int|
        #![trigger g2.th[leader + lt].o_tile[oi]]
        0 <= lt < 128 && 0 <= oi < o_len implies {
        let t = leader + lt;
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
        let tile = g.th[t].o_tile[oi];
        let tile2 = g2.th[t].o_tile[oi];
        let oid = ctx.plan.regs.o_regs@[oi].id;
        let ch = (ctx.svc.wgmma_choices)(
            ctx.c,
            wg,
            pre.wgmma_ordinal[wg],
            wg::d_coord(lt, oi).0,
            wg::d_coord(lt, oi).1,
        );
        &&& s2_tile_extended(rv, g.th[t].o_acc[oi], tile, kb, ch, tile2)
        &&& pw.result_words[lt][oid] == tile2.num_words[kb + 1] as int
        &&& pw.result_ideals[lt][oid] == rv.samples().fold(
            0,
            tile2.lo + 16 * (kb + 1),
            tile2.m_new_ideal,
        ).numerator
    } by {
        let (row_loc, col_loc) = wg::d_coord(lt, oi);
        lemma_d_inverse(lt, oi, n_dim);
        assert(0 <= row_loc < 64 && 0 <= col_loc < n_dim && wg::d_slot(row_loc, col_loc) == (
            lt,
            oi,
        ));
        assert forall|k: int| 0 <= k < 16 implies {
            let hb = #[trigger] general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, col_loc, k);
            let vh = ctx.v_half((g.th[leader].iter as int) * 64 + 16 * kb + k, col_loc);
            smem_halves(pre.smem).dom().contains(hb) && smem_halves(pre.smem)[hb] == vh
                && smem_ideal_typed(Storage::Bf16, pre.smem_ideal, hb) == Some(
                Cut::point(Storage::Bf16.decode(vh as int)),
            )
        } by {
            touch(general_wgmma_row(&ctx.l, ctx.place(), wb, n_dim, col_loc, k));
        }
        lemma_hopper_s2_step_cell(ctx, pre, g, wg, kb, (row_loc, col_loc));
        assert(wgmma_rs_cell_ok(env, a, pre, pw, row_loc, col_loc));
        reveal(wgmma_rs_cell_ok);
    }
}

proof fn lemma_s2_issue_pending(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s2_issue_pc(
                ctx,
                kb,
            ) as nat,
        hopper_wg_env(ctx).step_wg(pre, post, wg, s2_issue_pc(ctx, kb) as nat),
    ensures
        tc_inv_pending(ctx, post, s2_issued_ghost(ctx, pre, g, wg, kb)),
        forall|r: int| #[trigger]
            post.pending_wgmmas.last().smem_rows.contains(r) ==> ctx.vt_base() <= r && r + 16
                <= ctx.vt_base() + (ctx.geo().feat_dim as int) * 128,
{
    hide(general_wgmma_tile_readable);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(Cut::point);
    hide(Storage::decode);
    hide(s2_next_tile);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_s2_instruction(ctx, wg, kb);
    let spc = s2_issue_pc(ctx, kb) as nat;
    let a = s2_step_args(ctx, wg, kb);
    let env = hopper_wg_env(ctx);
    let leader = 128 * wg;
    let n_dim = ctx.geo().feat_dim as int;
    let o_len = ctx.geo().o_reg_count() as int;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()) by {
        reveal(tc_inv_shapes);
    }
    lemma_wg_same_iter(ctx, pre, g, wg, spc);
    lemma_hopper_vt_wgmma_readable(ctx, pre, g, wg, kb);
    lemma_wg_rs_unpack(env, a, pre, post);
    let pw = post.pending_wgmmas.last();
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let g2 = s2_issued_ghost(ctx, pre, g, wg, kb);
    assert(forall|r: int| #[trigger]
        pw.smem_rows.contains(r) ==> ctx.vt_base() <= r && r + 16 <= ctx.vt_base() + n_dim * 128)
        by {
        assert forall|r: int| #[trigger] pw.smem_rows.contains(r) implies ctx.vt_base() <= r && r
            + 16 <= ctx.vt_base() + n_dim * 128 by {
            let (col, k) = choose|col: int, k: int|
                wgmma_desc::coordinate(n_dim, col, k) && #[trigger] general_wgmma_row(
                    &ctx.l,
                    ctx.place(),
                    wb,
                    n_dim,
                    col,
                    k,
                ) == Some(r);
            touch(general_wgmma_row(&ctx.l, ctx.place(), wb, n_dim, col, k));
        }
    }
    assert(g.q_phase is Ready) by {
        reveal(tc_inv_threads);
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[leader + 0]);
        assert(tc_th_persist_ok(ctx, pre, g, leader));
        assert(g.th[leader].q_waited);
    }
    assert(tc_inv_pending(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        assert(pre.pending_stores.len() == 0) by {
            touch(pre.pending_stores[0]);
        }
        assert(pw.d_reg_ids != regf32_seq_set(ctx.plan.lp.s_regs@)) by {
            reveal(tc_regs_disjoint);
            lemma_regf32_seq_set_contains(ctx.plan.regs.o_regs@, 0);
            if pw.d_reg_ids == regf32_seq_set(ctx.plan.lp.s_regs@) {
                let si = lemma_regf32_seq_set_in(ctx.plan.lp.s_regs@, ctx.plan.regs.o_regs@[0].id);
                touch(ctx.plan.lp.s_regs@[si]);
                touch(ctx.plan.regs.o_regs@[0]);
            }
        }
        assert forall|id: u32| #[trigger] pw.a_reg_ids.contains(id) implies exists|k: int|
            0 <= k < 16 && id == (#[trigger] ctx.plan.lp.lsc@[k]).id by {
            if id == a.a_r4[0].id {
                touch(ctx.plan.lp.lsc@[4 * kb]);
            } else if id == a.a_r4[1].id {
                touch(ctx.plan.lp.lsc@[4 * kb + 1]);
            } else if id == a.a_r4[2].id {
                touch(ctx.plan.lp.lsc@[4 * kb + 2]);
            } else {
                touch(ctx.plan.lp.lsc@[4 * kb + 3]);
            }
        }
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
            ctx,
            g2,
            #[trigger] post.pending_loads[i],
        ) by {
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
        }
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
            ctx,
            g2,
            #[trigger] post.pending_wgmmas[pi],
        ) by {
            if pi < pre.pending_wgmmas.len() {
                assert(post.pending_wgmmas[pi] == pre.pending_wgmmas[pi]);
            }
        }
    }
}

/// Preservation of `tc_cta_inv && tc_wgmma_local_inv` across Stage-2 `WgmmaMmaAsyncRsBf16` (`kb in 0..4`).
pub proof fn lemma_hopper_s2_step_mma_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s2_issue_pc(
                ctx,
                kb,
            ) as nat,
        hopper_wg_env(ctx).step_wg(pre, post, wg, s2_issue_pc(ctx, kb) as nat),
    ensures
        tc_product(ctx, g, g2, (128 * wg, 128), false),
        g2.vt == g.vt && g2.slots == g.slots,
        forall|u: int| 0 <= u < ctx.n_threads() ==> (#[trigger] g2.th[u]).iter == g.th[u].iter,
        tc_cta_inv(ctx, post, g2),
        tc_wgmma_local_inv(ctx, post, g2),
{
    hide(s2_next_tile);
    hide(general_wgmma_row);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_s2_instruction(ctx, wg, kb);
    let spc = s2_issue_pc(ctx, kb) as nat;
    let a = s2_step_args(ctx, wg, kb);
    let env = hopper_wg_env(ctx);
    let leader = 128 * wg;
    let n_dim = ctx.geo().feat_dim as int;
    let o_len = ctx.geo().o_reg_count() as int;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()) by {
        reveal(tc_inv_shapes);
    }
    lemma_wg_same_iter(ctx, pre, g, wg, spc);
    lemma_wg_rs_unpack(env, a, pre, post);
    let pw = post.pending_wgmmas.last();
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let g2 = s2_issued_ghost(ctx, pre, g, wg, kb);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] g2.th[t]).o_tile.len()
        == ctx.geo().o_reg_count() by {
        reveal(tc_inv_shapes);
        touch(pre.threads[t]);
    }
    lemma_s2_wg_cta_frame(ctx, pre, post, g, g2, (wg, spc));
    lemma_s2_issue_pending(ctx, pre, post, g, wg, kb);
    lemma_s2_issued_tiles(ctx, pre, post, g, wg, kb);
    lemma_s2_issue_threads(ctx, pre, post, g, wg, kb);
    lemma_s2_issue_local(ctx, pre, post, g, wg, kb);
    assert forall|t: int| leader <= t < leader + 128 implies tc_tile_frame(
        ctx,
        g.th[t],
        #[trigger] g2.th[t],
    ) by {
        reveal(s2_issued_tiles);
        assert(g2.th[t] == g2.th[leader + (t - leader)]);
        assert(o_len > 2);
        touch((g2.th[leader + (t - leader)].o_tile[0], g2.th[leader + (t - leader)].o_tile[2]));
        assert forall|i: int| 0 <= i < o_len implies {
            let a = g.th[t].o_tile[i];
            let b = #[trigger] g2.th[t].o_tile[i];
            &&& a.lo == b.lo && a.hi == b.hi
            &&& a.m_new == b.m_new && a.m_new_ideal == b.m_new_ideal
            &&& a.p_bf16 == b.p_bf16
        } by {
            touch(g2.th[leader + (t - leader)].o_tile[i]);
        }
    }
    g2
}

} // verus!
