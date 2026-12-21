//! Separation of a Stage-1 score write from other lanes and earlier tiles.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_s1_plan::*;
use super::types::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub open spec fn score_update(
    ctx: TcCtaCtx,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
    i: int,
) -> bool {
    let row = tc_o_row(ctx, t, i);
    let r = row - ctx.q_cta_row0();
    let j = (g.th[t].iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
    let w = g2.th[t].s_scaled[i];
    &&& 0 <= i < ctx.geo().s_reg_count()
    &&& 0 <= r < g.row_scores.len() && 0 <= j < g.row_scores[r].len()
    &&& tc_scaled_score(ctx.geo().feat_dim, ctx.row_dot(row, j), w)
    &&& g2.row_scores == g.row_scores.update(r, g.row_scores[r].update(j, w))
}

pub proof fn lemma_rescaling_same_phase(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, u: int)
    requires
        ctx.wf(),
        tc_rescaling_local_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        0 <= u < ctx.n_threads(),
        t / 32 == u / 32,
    ensures
        tc_warp_phase(ctx.plan.pcs, g.th[t].iter, st.threads[t].pc) == tc_warp_phase(
            ctx.plan.pcs,
            g.th[u].iter,
            st.threads[u].pc,
        ),
{
    lemma_prologue_geo_facts(ctx);
    let p = ctx.plan.pcs;
    let w = t / 32;
    reveal(tc_rescaling_local_inv);
    assert(t == 32 * w + t % 32 && u == 32 * w + u % 32);
    assert(tc_warp_phase(p, g.th[32 * w + t % 32].iter, st.threads[32 * w + t % 32].pc)
        == tc_warp_phase(p, g.th[32 * w].iter, st.threads[32 * w].pc));
    assert(tc_warp_phase(p, g.th[32 * w + u % 32].iter, st.threads[32 * w + u % 32].pc)
        == tc_warp_phase(p, g.th[32 * w].iter, st.threads[32 * w].pc));
}

pub proof fn lemma_other_lane_scores(
    ctx: TcCtaCtx,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
    i: int,
    u: int,
)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        0 <= u < ctx.n_threads(),
        t != u,
        score_update(ctx, g, g2, t, i),
    ensures
        forall|k: int|
            #![trigger tc_s_col(ctx,u,k)]
            0 <= k < ctx.geo().s_reg_count() ==> {
                let r = tc_o_row(ctx, u, k) - ctx.q_cta_row0();
                let j = (g.th[u].iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, u, k);
                g2.row_scores[r][j] == g.row_scores[r][j]
            },
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let bc = ctx.geo().bc as nat;
    let r = tc_o_row(ctx, t, i) - ctx.q_cta_row0();
    let j = (g.th[t].iter * bc) as int + tc_s_col(ctx, t, i);
    assert forall|k: int| #![trigger tc_s_col(ctx,u,k)] 0 <= k < ctx.geo().s_reg_count() implies {
        let s = tc_o_row(ctx, u, k) - ctx.q_cta_row0();
        let h = (g.th[u].iter * bc) as int + tc_s_col(ctx, u, k);
        g2.row_scores[s][h] == g.row_scores[s][h]
    } by {
        let s = tc_o_row(ctx, u, k) - ctx.q_cta_row0();
        let h = (g.th[u].iter * bc) as int + tc_s_col(ctx, u, k);
        if r == s && j == h {
            assert(0 <= tc_s_col(ctx, t, i) < bc && 0 <= tc_s_col(ctx, u, k) < bc);
            lemma_fundamental_div_mod_converse(
                j,
                bc as int,
                g.th[t].iter as int,
                tc_s_col(ctx, t, i),
            );
            lemma_fundamental_div_mod_converse(
                h,
                bc as int,
                g.th[u].iter as int,
                tc_s_col(ctx, u, k),
            );
            assert(tc_s_col(ctx, t, i) == tc_s_col(ctx, u, k));
            lemma_s_coord_injective(ctx, t, i, u, k);
        }
    }
}

proof fn lemma_earlier_tile(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, u: int, oi: int)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        tc_rescaling_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        0 <= u < ctx.n_threads(),
        u / 32 == t / 32,
        ctx.plan.pcs.scale_pc <= pre.threads[t].pc < ctx.plan.pcs.max_shfl0_pc,
        ctx.plan.pcs.stage2_pc <= pre.threads[u].pc < ctx.plan.pcs.advance_pc,
        0 <= oi < ctx.geo().o_reg_count(),
    ensures
        g.th[u].o_tile[oi].hi == (g.th[t].iter * (ctx.geo().bc as nat)) as int,
{
    lemma_rescaling_plan(ctx);
    lemma_rescaling_same_phase(ctx, pre, g, t, u);
    assert(g.th[u].iter + 1 == g.th[t].iter);
    assert(tc_th_loop_s2_ok(ctx, pre, g, u)) by {
        reveal(tc_inv_threads);
    }
}

pub proof fn lemma_same_row_group(ctx: TcCtaCtx, t: int, u: int, i: int, k: int)
    requires
        tc_o_row(ctx, t, i) == tc_o_row(ctx, u, k),
    ensures
        t / 4 == u / 4,
        t / 32 == u / 32,
        tc_s_row_bit(i) == tc_s_row_bit(k),
{
    assert(t == 128 * (t / 128) + 32 * ((t % 128) / 32) + t % 32);
    assert(u == 128 * (u / 128) + 32 * ((u % 128) / 32) + u % 32);
    assert(t / 128 == u / 128 && (t % 128) / 32 == (u % 128) / 32 && t % 32 / 4 == u % 32 / 4);
}

proof fn lemma_disjoint_cell(
    ctx: TcCtaCtx,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
    i: int,
    cell: (int, int, int),
)
    requires
        score_update(ctx, g, g2, t, i),
        tc_o_row(ctx, t, i) != tc_o_row(ctx, cell.0, cell.1) || g2.th[cell.0].o_tile[cell.1].hi <= (
        g.th[t].iter * (ctx.geo().bc as nat)) as int,
    ensures
        ({
            let tile = g2.th[cell.0].o_tile[cell.1];
            let r = tc_o_row(ctx, cell.0, cell.1) - ctx.q_cta_row0();
            let j = cell.2;
            tile.lo <= j < tile.hi ==> g2.row_scores[r][j] == g.row_scores[r][j]
        }),
{
    assert(tc_s_col(ctx, t, i) >= 0);
}

pub proof fn lemma_rescaling_active_scores(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        tc_rescaling_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.scale_pc <= pre.threads[t].pc < ctx.plan.pcs.max_shfl0_pc,
        post.threads[t].pc < ctx.plan.pcs.stage2_pc,
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> (#[trigger] post.threads[u]).pc
                == pre.threads[u].pc && g2.th[u].o_tile == g.th[u].o_tile,
        g2.row_scores == g.row_scores || (exists|i: int| #[trigger] score_update(ctx, g, g2, t, i)),
    ensures
        active_scores_unchanged(ctx, post, g, g2),
{
    hide(tc_o_row);
    hide(score_update);
    let p = ctx.plan.pcs;
    assert forall|u: int|
        0 <= u < ctx.n_threads() && p.stage2_pc <= (#[trigger] post.threads[u]).pc
            < p.advance_pc implies tile_scores_unchanged(ctx, g, g2, u) by {
        assert(pre.threads[u].pc == post.threads[u].pc && g2.th[u].o_tile == g.th[u].o_tile);
        assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() implies {
            let tile = #[trigger] g2.th[u].o_tile[oi];
            let r = tc_o_row(ctx, u, oi) - ctx.q_cta_row0();
            forall|j: int|
                #![trigger g2.row_scores[r][j]]
                tile.lo <= j < tile.hi ==> g2.row_scores[r][j] == g.row_scores[r][j]
        } by {
            if g2.row_scores != g.row_scores {
                let i = choose|i: int| #[trigger] score_update(ctx, g, g2, t, i);
                if tc_o_row(ctx, t, i) == tc_o_row(ctx, u, oi) {
                    lemma_same_row_group(ctx, t, u, i, oi);
                    lemma_earlier_tile(ctx, pre, g, t, u, oi);
                }
                let tile = g2.th[u].o_tile[oi];
                let r = tc_o_row(ctx, u, oi) - ctx.q_cta_row0();
                assert forall|j: int| tile.lo <= j < tile.hi implies #[trigger] g2.row_scores[r][j]
                    == g.row_scores[r][j] by {
                    lemma_disjoint_cell(ctx, g, g2, t, i, (u, oi, j));
                }
            }
        }
    }
}

} // verus!
