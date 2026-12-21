//! Stage-2 entry across updates outside the participating warpgroup.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_rescaling_aux::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_frame_s2_entry_one(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g) && tc_inv_shapes(ctx, post, g2),
        tc_hopper_wg_ok(ctx, pre, g, t / 128),
        wgmma_frame_hyps(ctx, pre, post, g, g2),
        ctx.plan.pcs.stage2_pc as nat <= post.threads[t].pc < ctx.plan.pcs.advance_pc as nat,
        post.threads[t].pc == pre.threads[t].pc && g2.th[t].iter == g.th[t].iter,
    ensures
        tc_hopper_s2_entry_ok(ctx, post, g2, t),
{
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(Samples::fold);
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(wgmma_frame_hyps);
    let wg = t / 128;
    let leader = 128 * wg;
    let lt = t - leader;
    let pcs = ctx.plan.pcs;
    let n_s = (4 * ctx.geo().d_halves) as nat;
    assert(ctx.t_wg(t) == wg && 0 <= lt < 128);
    touch((pre.threads[leader + lt], post.threads[t]));
    assert(tc_hopper_s2_entry_ok(ctx, pre, g, t));
    assert(post.threads[t] == pre.threads[t] && g2.th[t].o_tile == g.th[t].o_tile);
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
            if post.threads[leader + u].pc != pre.threads[leader + u].pc || g2.th[leader + u].iter
                != g.th[leader + u].iter {
                assert(post.threads[leader + u].pc == pcs.stage2_pc as nat && tc_wg_sub_epoch(
                    ctx,
                    post.threads[t].pc,
                ) == n_s + 3);
                assert(post.threads[t].pc == pcs.stage2_pc as nat);
                assert((leader + u) / 128 == t / 128);
                touch((g2.th[leader + u].p_bf16[si], g2.th[t].o_tile[oi]));
            } else {
                touch(g.th[leader + u].p_bf16[si]);
            }
        }
    }
    lemma_hopper_score_frame(ctx, pre, post, g, g2, t);
}

} // verus!
