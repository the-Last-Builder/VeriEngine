//! Row validity and preservation of live Stage-2 scores across writes to other tiles.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::types::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_ctx_row_vecs_valid(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    row: int,
    col: int,
)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, st, g),
        ctx.q_cta_row0() <= row < ctx.q_cta_row0() + (ctx.geo().br as int),
        0 <= col < ctx.geo().feat_dim as int,
    ensures
        ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]).valid(),
{
    reveal(tc_inv_shapes);
    lemma_tc_row_vecs_valid(ctx, g.row_scores, row - ctx.q_cta_row0(), col);
}

/// Scores outside a live tile can still be written by other warps.
pub open spec fn tile_scores_unchanged(
    ctx: TcCtaCtx,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
) -> bool {
    forall|oi: int|
        0 <= oi < ctx.geo().o_reg_count() ==> {
            let tile = #[trigger] g2.th[t].o_tile[oi];
            let r = tc_o_row(ctx, t, oi) - ctx.q_cta_row0();
            forall|j: int|
                #![trigger g.row_scores[r][j]]
                #![trigger g2.row_scores[r][j]]
                tile.lo <= j < tile.hi ==> g2.row_scores[r][j] == g.row_scores[r][j]
        }
}

pub open spec fn active_scores_unchanged(
    ctx: TcCtaCtx,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
) -> bool {
    let pcs = ctx.plan.pcs;
    forall|u: int|
        #![trigger post.threads[u]]
        #![trigger tile_scores_unchanged(ctx,g,g2,u)]
        0 <= u < ctx.n_threads() && pcs.stage2_pc as nat <= post.threads[u].pc
            < pcs.advance_pc as nat ==> tile_scores_unchanged(ctx, g, g2, u)
}

#[verifier::opaque]
pub open spec fn tile_score_hit(ctx: TcCtaCtx, g: TcCtaGhost, t: int, oi: int) -> bool {
    let tile = g.th[t].o_tile[oi];
    let acc = g.th[t].o_acc[oi];
    let row = tc_o_row(ctx, t, oi);
    let r = row - ctx.q_cta_row0();
    let f = Storage::F32;
    (acc.mass_ge_one && f.decode(acc.m_word) == f.decode(tile.m_new)) || (exists|j: int|
        tile.lo <= j < tile.hi && j <= row && f.decode(#[trigger] g.row_scores[r][j]) == f.decode(
            tile.m_new,
        ))
}

pub proof fn lemma_tile_score_hit(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        tc_hopper_s2_entry_ok(ctx, pre, g, t),
        tile_scores_unchanged(ctx, g, g2, t),
        g2.th[t].o_tile == g.th[t].o_tile,
        g2.th[t].o_acc == g.th[t].o_acc,
    ensures
        forall|oi: int|
            #![trigger g2.th[t].o_tile[oi]]
            0 <= oi < ctx.geo().o_reg_count() ==> tile_score_hit(ctx, g2, t, oi),
{
    assert forall|oi: int|
        #![trigger tile_score_hit(ctx,g2,t,oi)]
        0 <= oi < ctx.geo().o_reg_count() implies tile_score_hit(ctx, g2, t, oi) by {
        reveal(tc_hopper_s2_entry_ok);
        reveal(tile_score_hit);
        touch((g.th[t].o_tile[oi], g2.th[t].o_tile[oi]));
        assert(tile_score_hit(ctx, g, t, oi));
        let tile = g.th[t].o_tile[oi];
        let row = tc_o_row(ctx, t, oi);
        let r = row - ctx.q_cta_row0();
        let f = Storage::F32;
        if exists|j: int|
            tile.lo <= j < tile.hi && j <= row && f.decode(#[trigger] g.row_scores[r][j])
                == f.decode(tile.m_new) {
            let j = choose|j: int|
                tile.lo <= j < tile.hi && j <= row && f.decode(#[trigger] g.row_scores[r][j])
                    == f.decode(tile.m_new);
            assert(g2.row_scores[r][j] == g.row_scores[r][j]);
            assert(exists|k: int|
                tile.lo <= k < tile.hi && k <= row && f.decode(#[trigger] g2.row_scores[r][k])
                    == f.decode(tile.m_new));
        }
    }
}

/// Transfer the unmodified accumulator registers and their ideal values across a score write.
pub proof fn lemma_hopper_score_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        tc_hopper_s2_entry_ok(ctx, pre, g, t),
        tile_scores_unchanged(ctx, g, g2, t),
        post.threads[t] == pre.threads[t],
        post.ideal_regs[t] == pre.ideal_regs[t],
        g2.th[t].o_tile == g.th[t].o_tile,
        g2.th[t].o_acc == g.th[t].o_acc,
        ({
            let leader = 128 * (t / 128);
            let pcs = ctx.plan.pcs;
            forall|oi: int|
                0 <= oi < ctx.geo().o_reg_count() as int ==> {
                    let row = tc_o_row(ctx, t, oi);
                    let tile = #[trigger] g2.th[t].o_tile[oi];
                    forall|u: int, si: int|
                        0 <= u < 128 && 0 <= si < 32 && pcs.stage2_pc as nat <= post.threads[leader
                            + u].pc < pcs.advance_pc as nat && g2.th[leader + u].iter
                            == g2.th[t].iter && tc_o_row(ctx, leader + u, si) == row ==> {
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
                }
        }),
    ensures
        tc_hopper_s2_entry_ok(ctx, post, g2, t),
{
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(Samples::fold);
    lemma_tile_score_hit(ctx, pre, g, g2, t);
    reveal(tile_score_hit);
    reveal(tc_hopper_s2_entry_ok);
    let leader = 128 * ctx.t_wg(t);
    let p = ctx.plan.pcs;
    let th = post.threads[t];
    let gt = g2.th[t];
    let regs = &ctx.plan.regs;
    let o_len = ctx.geo().o_reg_count() as int;
    let q_cta = ctx.q_cta_row0();

    let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
    assert forall|oi: int|
        #![trigger gt.o_tile[oi]]
        #![trigger regs.o_regs@[oi]]
        #![trigger tc_o_row(ctx,t,oi)]
        #![trigger gt.o_acc[oi]]
        0 <= oi < o_len implies {
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let rv = ctx.row_vecs(row, col, g2.row_scores[row - q_cta]);
        let tile = gt.o_tile[oi];
        let acc = gt.o_acc[oi];
        &&& spec_current_f(th, regs.o_regs@[oi]) == Ok(tile.num_rescaled)
        &&& ideal_reg(th, iv, regs.o_regs@[oi]) == Some(
            rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator,
        )
        &&& ((acc.mass_ge_one && Storage::F32.decode(acc.m_word) == Storage::F32.decode(tile.m_new))
            || exists|j: int|
            tile.lo <= j < tile.hi && j <= row && Storage::F32.decode(
                #[trigger] g2.row_scores[row - q_cta][j],
            ) == Storage::F32.decode(tile.m_new))
        &&& (forall|u: int, si: int|
            0 <= u < 128 && 0 <= si < 32 && post.threads[leader + u].pc
                >= ctx.plan.pcs.stage2_pc as nat && post.threads[leader + u].pc
                < ctx.plan.pcs.advance_pc as nat && g2.th[leader + u].iter == gt.iter && tc_o_row(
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
            })
    } by {
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let r = row - ctx.q_cta_row0();
        touch((g.th[t].o_tile[oi], g2.th[t].o_tile[oi]));
        assert(ctx.row_vecs(row, col, g.row_scores[r]).samples() == ctx.row_vecs(
            row,
            col,
            g2.row_scores[r],
        ).samples());
        assert(tile_score_hit(ctx, g2, t, oi));
    }
}

} // verus!
