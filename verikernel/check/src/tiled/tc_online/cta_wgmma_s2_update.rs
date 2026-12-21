//! Stage-2 register and pending group invariants after issue.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_model_rs::*;
use super::cta_wgmma_s2_issue::*;
use super::cta_wgmma_s2_pending::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_wg_util::*;
use super::error_p_bf16::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

spec fn s2_registers(ctx: TcCtaCtx, g: TcCtaGhost, g2: TcCtaGhost, wg: int) -> bool {
    forall|t: int, oi: int|
        128 * wg <= t < 128 * wg + 128 && 0 <= oi < ctx.geo().o_reg_count() as int ==> {
            let before = g.th[t].o_tile[oi];
            let after = #[trigger] g2.th[t].o_tile[oi];
            let row = tc_o_row(ctx, t, oi);
            let rv = ctx.row_vecs(row, tc_o_col(ctx, t, oi), g.row_scores[row - ctx.q_cta_row0()]);
            &&& tc_bf16_tile_valid(rv, g.th[t].o_acc[oi], after)
            &&& after.lo == before.lo && after.hi == before.hi
            &&& after.m_new == before.m_new && after.m_new_ideal == before.m_new_ideal
            &&& after.num_rescaled == before.num_rescaled && after.mass_next == before.mass_next
            &&& after.p_bf16 == before.p_bf16
        }
}

proof fn lemma_s2_registers(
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
        s2_issued_tiles(ctx, pre, post, g, wg, kb),
        wg_issue_frame(pre, post, ctx.n_threads(), wg, s2_issue_pc(ctx, kb) as nat),
        tc_inv_shapes(ctx, post, s2_issued_ghost(ctx, pre, g, wg, kb)),
    ensures
        s2_registers(ctx, g, s2_issued_ghost(ctx, pre, g, wg, kb), wg),
{
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(Samples::fold);
    hide(wg::d_coord);
    hide(s2_next_tile);
    hide(resolve_bf16_dot);
    reveal(s2_issued_tiles);
    let g2 = s2_issued_ghost(ctx, pre, g, wg, kb);
    let leader = 128 * wg;
    assert forall|t: int, oi: int|
        leader <= t < leader + 128 && 0 <= oi < ctx.geo().o_reg_count() as int implies {
        let before = g.th[t].o_tile[oi];
        let after = #[trigger] g2.th[t].o_tile[oi];
        let row = tc_o_row(ctx, t, oi);
        let rv = ctx.row_vecs(row, tc_o_col(ctx, t, oi), g.row_scores[row - ctx.q_cta_row0()]);
        &&& tc_bf16_tile_valid(rv, g.th[t].o_acc[oi], after)
        &&& after.lo == before.lo && after.hi == before.hi
        &&& after.m_new == before.m_new && after.m_new_ideal == before.m_new_ideal
        &&& after.num_rescaled == before.num_rescaled && after.mass_next == before.mass_next
        &&& after.p_bf16 == before.p_bf16
    } by {
        touch(g2.th[leader + (t - leader)].o_tile[oi]);
    }
}

proof fn lemma_s2_register_entry(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        tc_hopper_s2_entry_ok(ctx, pre, g, t),
        s2_registers(ctx, g, g2, ctx.t_wg(t)),
        post.threads[t].f == pre.threads[t].f,
        post.ideal_regs == pre.ideal_regs,
        post.global_ideal == pre.global_ideal,
        g.row_scores == g2.row_scores,
        g.th[t].o_acc == g2.th[t].o_acc,
        g.th[t].iter == g2.th[t].iter,
        forall|u: int|
            0 <= u < 128 ==> {
                let v = 128 * ctx.t_wg(t) + u;
                &&& ctx.plan.pcs.stage2_pc as nat <= (#[trigger] pre.threads[128 * ctx.t_wg(t)
                    + u]).pc < ctx.plan.pcs.advance_pc as nat
                &&& g.th[v].p_bf16 == g2.th[v].p_bf16
                &&& g.th[v].iter == g2.th[v].iter
            },
    ensures
        tc_hopper_s2_entry_ok(ctx, post, g2, t),
{
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(Samples::fold);
    hide(tc_s_col);
    hide(Storage::decode);
    let pcs = ctx.plan.pcs;
    let leader = 128 * ctx.t_wg(t);
    assert(leader <= t < leader + 128);
    reveal(tc_hopper_s2_entry_ok);
    assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() as int implies {
        let row = tc_o_row(ctx, t, oi);
        let tile = #[trigger] g2.th[t].o_tile[oi];
        forall|u: int, si: int|
            0 <= u < 128 && 0 <= si < 32 && pcs.stage2_pc as nat <= post.threads[leader + u].pc
                < pcs.advance_pc as nat && g2.th[leader + u].iter == g2.th[t].iter && tc_o_row(
                ctx,
                leader + u,
                si,
            ) == row ==> {
                let mi_u = if (si % 4) < 2 {
                    g2.th[leader + u].o_tile[0].m_new_ideal
                } else {
                    g2.th[leader + u].o_tile[2].m_new_ideal
                };
                (#[trigger] g2.th[leader + u].p_bf16[si]) == tile.p_bf16[tc_s_col(
                    ctx,
                    leader + u,
                    si,
                )] && mi_u == tile.m_new_ideal
            }
    } by {
        touch(g.th[t].o_tile[oi]);
        assert forall|u: int, si: int|
            0 <= u < 128 && 0 <= si < 32 && pcs.stage2_pc as nat <= post.threads[leader + u].pc
                < pcs.advance_pc as nat && g2.th[leader + u].iter == g2.th[t].iter && tc_o_row(
                ctx,
                leader + u,
                si,
            ) == tc_o_row(ctx, t, oi) implies {
            let mi_u = if (si % 4) < 2 {
                g2.th[leader + u].o_tile[0].m_new_ideal
            } else {
                g2.th[leader + u].o_tile[2].m_new_ideal
            };
            (#[trigger] g2.th[leader + u].p_bf16[si]) == g2.th[t].o_tile[oi].p_bf16[tc_s_col(
                ctx,
                leader + u,
                si,
            )] && mi_u == g2.th[t].o_tile[oi].m_new_ideal
        } by {
            touch((pre.threads[leader + u], post.threads[leader + u]));
            touch(g.th[leader + u].p_bf16[si]);
            touch(g2.th[leader + u].o_tile[0]);
            touch(g2.th[leader + u].o_tile[2]);
        }
    }
}

pub(super) proof fn lemma_s2_issue_threads(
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
        s2_issued_tiles(ctx, pre, post, g, wg, kb),
        wg_issue_frame(pre, post, ctx.n_threads(), wg, s2_issue_pc(ctx, kb) as nat),
        tc_inv_shapes(ctx, post, s2_issued_ghost(ctx, pre, g, wg, kb)),
    ensures
        tc_inv_threads(ctx, post, s2_issued_ghost(ctx, pre, g, wg, kb)),
{
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(Samples::fold);
    hide(tc_weight_ideal);
    hide(Storage::decode);
    hide(s2_next_tile);
    lemma_s2_registers(ctx, pre, post, g, wg, kb);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let leader = 128 * wg;
    let o_len = ctx.geo().o_reg_count() as int;
    let g2 = s2_issued_ghost(ctx, pre, g, wg, kb);
    assert(tc_inv_threads(ctx, post, g2)) by {
        reveal(tc_inv_threads);
        assert forall|t: int| 0 <= t < ctx.n_threads() implies {
            let upc = (#[trigger] post.threads[t]).pc;
            if upc < ctx.plan.pcs.loop_hdr_pc as nat {
                tc_th_prologue_ok(ctx, post, g2, t)
            } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
                tc_th_persist_ok(ctx, post, g2, t) && tc_th_loop_ok(ctx, post, g2, t)
            } else {
                tc_th_persist_ok(ctx, post, g2, t) && tc_th_epi_ok(ctx, post, g2, t)
            }
        } by {
            touch(pre.threads[t]);
            if leader <= t < leader + 128 {
                let lt = t - leader;
                touch(pre.threads[leader + lt]);
                touch(g2.th[leader + lt].o_tile[0]);
                touch(g2.th[leader + lt].o_tile[2]);
                assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t));
                assert forall|oi: int| 0 <= oi < o_len implies (#[trigger] g2.th[t].o_tile[oi]).lo
                    == g.th[t].o_tile[oi].lo by {
                    touch(g.th[t].o_tile[oi]);
                    touch(g2.th[t].o_tile[oi]);
                }
            } else {
                lemma_hopper_th_unchanged(ctx, pre, post, g, g2, t);
            }
        }
    }
}

pub(super) proof fn lemma_s2_issue_local(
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
        s2_issued_tiles(ctx, pre, post, g, wg, kb),
        wg_issue_frame(pre, post, ctx.n_threads(), wg, s2_issue_pc(ctx, kb) as nat),
        tc_inv_shapes(ctx, post, s2_issued_ghost(ctx, pre, g, wg, kb)),
        forall|r: int| #[trigger]
            post.pending_wgmmas.last().smem_rows.contains(r) ==> ctx.vt_base() <= r && r + 16
                <= ctx.vt_base() + (ctx.geo().feat_dim as int) * 128,
    ensures
        tc_wgmma_local_inv(ctx, post, s2_issued_ghost(ctx, pre, g, wg, kb)),
{
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(Samples::fold);
    hide(s2_next_tile);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_hopper_global_ok);
    hide(tc_hopper_vt_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_s2_registers(ctx, pre, post, g, wg, kb);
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
    assert(post.pending_wgmmas =~= pre.pending_wgmmas.push(pw));
    assert(tc_wgmma_local_inv(ctx, post, g2)) by {
        reveal(tc_wgmma_local_inv);
        lemma_hopper_wg_global_vt_frame(ctx, pre, post, g, g2, (wg, spc));
        assert forall|wg2: int|
            0 <= wg2 < ctx.geo().n_wgs as int implies #[trigger] tc_hopper_wg_ok(
            ctx,
            post,
            g2,
            wg2,
        ) by {
            if wg2 == wg {
                assert(tc_hopper_wg_ok(ctx, pre, g, wg));
                let wgc = tc_wgmma_ops_per_iter(ctx.geo());
                let iter = g.th[leader].iter;
                let sub0 = tc_wg_sub_epoch(ctx, spc);
                let sub1 = tc_wg_sub_epoch(ctx, spc + 1);
                assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int))
                    by (nonlinear_arith);
                lemma_mod_multiples_vanish(iter as int, sub0 as int, wgc as int);
                lemma_mod_multiples_vanish(iter as int, sub1 as int, wgc as int);
                lemma_small_mod(sub0, wgc);
                lemma_small_mod(sub1, wgc);
                lemma_wg_pending_push(pre.pending_wgmmas, pw, wg as nat);
                touch(pre.threads[leader + 0]);
                touch(post.threads[leader + 0]);
                assert forall|lt: int|
                    #![trigger post.threads[leader + lt]]
                    0 <= lt < 128 implies tc_wg_epoch_of(
                    ctx,
                    g2.th[leader + lt].iter,
                    post.threads[leader + lt].pc,
                ) == tc_wg_epoch_of(ctx, iter, spc + 1) && tc_hopper_s2_entry_ok(
                    ctx,
                    post,
                    g2,
                    leader + lt,
                ) by {
                    assert(ctx.t_wg(leader + lt) == wg);
                    touch(pre.threads[leader + lt]);
                    touch(pre.wg_branch_history[leader + lt]);
                    let t = leader + lt;
                    assert(tc_hopper_s2_entry_ok(ctx, pre, g, t));
                    assert forall|u: int| 0 <= u < 128 implies {
                        let v = leader + u;
                        &&& ctx.plan.pcs.stage2_pc as nat <= (#[trigger] pre.threads[leader + u]).pc
                            < ctx.plan.pcs.advance_pc as nat
                        &&& g.th[v].p_bf16 == g2.th[v].p_bf16
                        &&& g.th[v].iter == g2.th[v].iter
                    } by {
                        touch(pre.threads[leader + u]);
                    }
                    lemma_s2_register_entry(ctx, pre, post, g, g2, t);
                }
                assert(sub0 == 4 * ctx.geo().d_halves + 4 + kb && sub1 == sub0 + 1);
                assert(wg_pending(pre.pending_wgmmas, wg as nat).len() == kb) by {
                    reveal(tc_hopper_s2_pending_ok);
                }
                lemma_s2_pending_group(ctx, pre, post, g, wg, kb);
            } else {
                lemma_wg_pending_push(pre.pending_wgmmas, pw, wg2 as nat);
                lemma_hopper_wg_other_preserved(ctx, pre, post, g, g2, wg2);
            }
        }
    }
}

} // verus!
