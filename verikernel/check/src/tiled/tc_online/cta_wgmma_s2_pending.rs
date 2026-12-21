//! Append the issued result and carry the earlier pending products forward.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_model_rs::*;
use super::cta_wgmma_s2_issue::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_s2_pending_group(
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
        wg_pending(pre.pending_wgmmas, wg as nat).len() == kb,
        kb > 0 ==> tc_hopper_s2_pending_ok(ctx, pre, g, wg, kb as nat, false),
    ensures
        tc_hopper_s2_pending_ok(
            ctx,
            post,
            s2_issued_ghost(ctx, pre, g, wg, kb),
            wg,
            (kb + 1) as nat,
            false,
        ),
{
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(Samples::fold);
    hide(wg::d_coord);
    hide(s2_next_tile);
    hide(resolve_bf16_dot);
    hide(general_wgmma_row);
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
    lemma_wg_rs_unpack(env, a, pre, post);
    let pw = post.pending_wgmmas.last();
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let g2 = s2_issued_ghost(ctx, pre, g, wg, kb);
    assert(post.pending_wgmmas =~= pre.pending_wgmmas.push(pw));
    lemma_wg_pending_push(pre.pending_wgmmas, pw, wg as nat);
    let wgp0 = wg_pending(pre.pending_wgmmas, wg as nat);
    assert(wgp0.len() == kb);
    let wgp1 = wg_pending(post.pending_wgmmas, wg as nat);
    assert(wgp1 == wgp0.push(pw));
    assert forall|pi: int| 0 <= pi < kb + 1 implies {
        let entry = #[trigger] wgp1[pi];
        &&& entry.warpgroup == wg as nat && entry.n_dim == ctx.geo().feat_dim
        &&& entry.d_reg_ids == regf32_seq_set(ctx.plan.regs.o_regs@)
        &&& entry.group_id == None
        &&& entry.result_words.len() == 128 && entry.result_ideals.len() == 128
        &&& (forall|r: int| #[trigger]
            entry.smem_rows.contains(r) ==> ctx.vt_base() <= r && r + 16 <= ctx.vt_base() + n_dim
                * 128)
    } by {
        if pi < kb {
            assert(wgp1[pi] == wgp0[pi]);
        } else {
            assert(wgp1[pi] == pw);
        }
    }
    assert forall|pi: int| #![trigger wgp1[pi]] 0 <= pi < kb + 1 implies forall|lt: int, oi: int|
        #![trigger wgp1[pi].result_words[lt][ctx.plan.regs.o_regs@[oi].id]]
        0 <= lt < 128 && 0 <= oi < o_len ==> {
            let t = leader + lt;
            let oid = ctx.plan.regs.o_regs@[oi].id;
            let rv = ctx.row_vecs(
                tc_o_row(ctx, t, oi),
                tc_o_col(ctx, t, oi),
                g2.row_scores[tc_o_row(ctx, t, oi) - ctx.q_cta_row0()],
            );
            let tile = g2.th[t].o_tile[oi];
            wgp1[pi].result_words[lt][oid] == tile.num_words[pi + 1] as int
                && wgp1[pi].result_ideals[lt][oid] == rv.samples().fold(
                0,
                tile.lo + 16 * (pi + 1),
                tile.m_new_ideal,
            ).numerator
        } by {
        if pi < kb {
            assert(wgp1[pi] == wgp0[pi]);
        } else {
            assert(wgp1[pi] == pw);
        }
        assert forall|lt: int, oi: int|
            #![trigger wgp1[pi].result_words[lt][ctx.plan.regs.o_regs@[oi].id]]
            0 <= lt < 128 && 0 <= oi < o_len implies {
            let t = leader + lt;
            let oid = ctx.plan.regs.o_regs@[oi].id;
            let rv = ctx.row_vecs(
                tc_o_row(ctx, t, oi),
                tc_o_col(ctx, t, oi),
                g2.row_scores[tc_o_row(ctx, t, oi) - ctx.q_cta_row0()],
            );
            let tile = g2.th[t].o_tile[oi];
            wgp1[pi].result_words[lt][oid] == tile.num_words[pi + 1] as int
                && wgp1[pi].result_ideals[lt][oid] == rv.samples().fold(
                0,
                tile.lo + 16 * (pi + 1),
                tile.m_new_ideal,
            ).numerator
        } by {
            touch(g2.th[leader + lt].o_tile[oi]);
            if pi < kb {
                touch(g.th[leader + lt].o_tile[oi].num_words[pi + 1]);
                touch(g2.th[leader + lt].o_tile[oi].num_words[pi + 1]);
                touch(
                    wg_pending(
                        pre.pending_wgmmas,
                        wg as nat,
                    )[pi].result_words[lt][ctx.plan.regs.o_regs@[oi].id],
                );
            }
        }
    }
}

/// Moving a group to the committed queue only assigns its group ID.
/// An unrelated step can also change the ghosts outside this warpgroup.
pub(super) proof fn lemma_s2_pending_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    group: (int, nat, bool, bool),
)
    requires
        tc_hopper_s2_pending_ok(ctx, pre, g, group.0, group.1, group.2),
        g2.row_scores == g.row_scores,
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] g2.th[128 * group.0 + lt]) == g.th[128 * group.0 + lt],
        if group.3 {
            &&& !group.2
            &&& post.next_wgmma_group[group.0] == pre.next_wgmma_group[group.0] + 1
            &&& wg_pending(post.pending_wgmmas, group.0 as nat).len() == group.1
            &&& forall|pi: int|
                0 <= pi < group.1 ==> (#[trigger] wg_pending(
                    post.pending_wgmmas,
                    group.0 as nat,
                )[pi]) == (PendingWgmma {
                    group_id: Some(pre.next_wgmma_group[group.0]),
                    ..wg_pending(pre.pending_wgmmas, group.0 as nat)[pi]
                })
        } else {
            &&& post.next_wgmma_group[group.0] == pre.next_wgmma_group[group.0]
            &&& wg_pending(post.pending_wgmmas, group.0 as nat) == wg_pending(
                pre.pending_wgmmas,
                group.0 as nat,
            )
        },
    ensures
        tc_hopper_s2_pending_ok(ctx, post, g2, group.0, group.1, group.2 || group.3),
{
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(Samples::fold);
    hide(regf32_seq_set);
    hide(wg_pending);
    let (wg, m, committed, commit) = group;
    let leader = 128 * wg;
    let w0 = wg_pending(pre.pending_wgmmas, wg as nat);
    let w1 = wg_pending(post.pending_wgmmas, wg as nat);
    let o_len = ctx.geo().o_reg_count() as int;
    assert forall|pi: int| 0 <= pi < m implies {
        let pw = #[trigger] w1[pi];
        &&& pw.warpgroup == wg as nat && pw.n_dim == ctx.geo().feat_dim
        &&& pw.d_reg_ids == regf32_seq_set(ctx.plan.regs.o_regs@)
        &&& pw.group_id == (if committed || commit {
            Some((post.next_wgmma_group[wg] - 1) as nat)
        } else {
            None
        })
        &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
        &&& pw.smem_rows == w0[pi].smem_rows
    } by {
        touch(w0[pi]);
        if commit {
            assert(w1[pi] == (PendingWgmma { group_id: Some(pre.next_wgmma_group[wg]), ..w0[pi] }));
        } else {
            assert(w1[pi] == w0[pi]);
        }
    }
    assert forall|pi: int| #![trigger w1[pi]] 0 <= pi < m implies forall|r: int| #[trigger]
        w1[pi].smem_rows.contains(r) ==> ctx.vt_base() <= r && r + 16 <= ctx.vt_base() + (
        ctx.geo().feat_dim as int) * 128 by {
        assert forall|r: int| #[trigger] w1[pi].smem_rows.contains(r) implies ctx.vt_base() <= r
            && r + 16 <= ctx.vt_base() + (ctx.geo().feat_dim as int) * 128 by {
            assert(w0[pi].smem_rows.contains(r));
        }
    }
    assert forall|pi: int| #![trigger w1[pi]] 0 <= pi < m implies forall|lt: int, oi: int|
        #![trigger w1[pi].result_words[lt][ctx.plan.regs.o_regs@[oi].id]]
        0 <= lt < 128 && 0 <= oi < o_len ==> {
            let t = leader + lt;
            let oid = ctx.plan.regs.o_regs@[oi].id;
            let row = tc_o_row(ctx, t, oi);
            let rv = ctx.row_vecs(row, tc_o_col(ctx, t, oi), g2.row_scores[row - ctx.q_cta_row0()]);
            let tile = g2.th[t].o_tile[oi];
            &&& w1[pi].result_words[lt][oid] == tile.num_words[pi + 1] as int
            &&& w1[pi].result_ideals[lt][oid] == rv.samples().fold(
                0,
                tile.lo + 16 * (pi + 1),
                tile.m_new_ideal,
            ).numerator
        } by {
        assert(w1[pi].result_words == w0[pi].result_words && w1[pi].result_ideals
            == w0[pi].result_ideals);
        assert forall|lt: int, oi: int|
            #![trigger w1[pi].result_words[lt][ctx.plan.regs.o_regs@[oi].id]]
            0 <= lt < 128 && 0 <= oi < o_len implies {
            let t = leader + lt;
            let oid = ctx.plan.regs.o_regs@[oi].id;
            let row = tc_o_row(ctx, t, oi);
            let rv = ctx.row_vecs(row, tc_o_col(ctx, t, oi), g2.row_scores[row - ctx.q_cta_row0()]);
            let tile = g2.th[t].o_tile[oi];
            &&& w1[pi].result_words[lt][oid] == tile.num_words[pi + 1] as int
            &&& w1[pi].result_ideals[lt][oid] == rv.samples().fold(
                0,
                tile.lo + 16 * (pi + 1),
                tile.m_new_ideal,
            ).numerator
        } by {
            touch(g2.th[leader + lt]);
            touch(w0[pi].result_words[lt][ctx.plan.regs.o_regs@[oi].id]);
        }
    }
}

} // verus!
