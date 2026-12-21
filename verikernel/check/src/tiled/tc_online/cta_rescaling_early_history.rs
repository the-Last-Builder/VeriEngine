//! Publish a completed pair of maxima and retain all earlier row witnesses.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_joined::*;
use super::cta_rescaling_record::*;
use super::cta_rescaling_scores::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn early_progress(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
) -> bool {
    &&& rescaling_context(ctx, pre, g) && scalar_in_range(ctx, pre, t)
    &&& scalar_progress(ctx, pre, post, g, g2, t)
    &&& pre.threads[t].pc < ctx.plan.pcs.ex2_pc
    &&& tc_cta_inv(ctx, post, g2) && active_scores_unchanged(ctx, post, g, g2)
}

proof fn lemma_pair_agree(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    gg: (TcCtaGhost, TcCtaGhost),
    tu: (int, int),
    r: int,
)
    requires
        early_progress(ctx, pre, post, gg.0, gg.1, tu.0),
        0 <= tu.1 < ctx.n_threads(),
        tu.0 / 4 == tu.1 / 4,
        tu.0 != tu.1,
        r == 0 || r == 2,
        pre.threads[tu.0].pc == ctx.plan.pcs.rescale_pc + 1,
    ensures
        row_max_matches(ctx, post, gg.1, tu.0, tu.1, r),
        row_max_matches(ctx, post, gg.1, tu.1, tu.0, r),
{
    lemma_rescaling_plan(ctx);
    let (t, u) = tu;
    let (g, g2) = gg;
    let p = ctx.plan.pcs;
    let a = pre.threads[t].pc;
    let b = pre.threads[u].pc;
    let it = g.th[t].iter;
    reveal(tc_inv_shapes);
    touch((post.threads[u], g2.th[u]));
    assert(t / 32 == u / 32);
    lemma_rescaling_same_phase(ctx, pre, g, t, u);
    assert(p.max_shfl1_pc + 2 < b <= p.sum_shfl0_pc && g.th[u].iter == it);
    let x = rescaling_lane(post, g2, t);
    let z = rescaling_lane(pre, g, u);
    let rb = r / 2;
    reveal(tc_rescaling_local_inv);
    assert(tc_rescaling_s1_ok(ctx, pre, g, u));
    assert(row_max_matches(ctx, pre, g, t, u, r)) by {
        reveal(rescaling_history);
    }
    assert(row_max_at(p, a, g.th[t], r, it) == row_max_at(p, b, g.th[u], r, it));
    if b > p.rescale_pc + 1 {
        assert(joined_max(ctx, x, t, rb)) by {
            reveal(lane_max_ok);
            if rb == 0 {
            } else {
            }
        }
        assert(joined_max(ctx, z, u, rb)) by {
            reveal(lane_max_ok);
            reveal(lane_ex2_ok);
            if rb == 0 {
            } else {
            }
        }
        lemma_joined_agree(ctx, x, z, t, u, rb);
    }
}

proof fn lemma_retained_pair(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    gg: (TcCtaGhost, TcCtaGhost),
    t: int,
    r: int,
)
    requires
        early_progress(ctx, pre, post, gg.0, gg.1, t),
        r == 0 || r == 2,
        pre.threads[t].pc != ctx.plan.pcs.rescale_pc + 1,
    ensures
        forall|k: nat| #[trigger]
            row_max_at(ctx.plan.pcs, post.threads[t].pc, gg.1.th[t], r, k) == row_max_at(
                ctx.plan.pcs,
                pre.threads[t].pc,
                gg.0.th[t],
                r,
                k,
            ),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let (g, g2) = gg;
    let p = ctx.plan.pcs;
    if pre.threads[t].pc > p.rescale_pc + 1 {
        lemma_record_rescaling(ctx, pre, post, g, t);
        touch(g2.th[t].o_tile[r]);
    }
}

pub proof fn lemma_early_history(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        early_progress(ctx, pre, post, g, g2, t),
    ensures
        rescaling_history(ctx, post, g2),
{
    lemma_rescaling_plan(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_rescaling_local_inv);
    reveal(rescaling_history);
    let p = ctx.plan.pcs;
    let n = ctx.n_threads();
    assert forall|u: int, v: int|
        0 <= u < n && 0 <= v < n && u / 4 == v / 4 implies #[trigger] packed_peers(
        ctx,
        post,
        g2,
        u,
        v,
    ) by {
        touch((post.threads[u], post.threads[v], g2.th[u], g2.th[v]));
        assert(packed_peers(ctx, pre, g, u, v));
    }
    assert forall|u: int, i: int|
        0 <= u < n && 0 <= i < ctx.geo().o_reg_count() implies #[trigger] mass_witness(
        ctx,
        post,
        g2,
        u,
        i,
    ) by {
        touch((post.threads[u], g2.th[u]));
        assert(mass_witness(ctx, pre, g, u, i));
        if p.stage2_pc <= post.threads[u].pc < p.advance_pc {
            assert(tile_scores_unchanged(ctx, g, g2, u));
            touch(g2.th[u].o_tile[i]);
            reveal(tile_score_hit);
            let v = g.th[u].o_tile[i];
            let row = tc_o_row(ctx, u, i);
            let r = row - ctx.q_cta_row0();
            let f = Storage::F32;
            if exists|j: int|
                v.lo <= j < v.hi && j <= row && f.decode(#[trigger] g.row_scores[r][j]) == f.decode(
                    v.m_new,
                ) {
                let j = choose|j: int|
                    v.lo <= j < v.hi && j <= row && f.decode(#[trigger] g.row_scores[r][j])
                        == f.decode(v.m_new);
                assert(g2.row_scores[r][j] == g.row_scores[r][j]);
            }
            assert(tile_score_hit(ctx, g2, u, i));
        }
    }
    assert forall|u: int, v: int, r: int|
        0 <= u < n && 0 <= v < n && u / 4 == v / 4 && (r == 0 || r
            == 2) implies #[trigger] row_max_matches(ctx, post, g2, u, v, r) by {
        touch((post.threads[u], post.threads[v], g2.th[u], g2.th[v]));
        assert(row_max_matches(ctx, pre, g, u, v, r));
        if u != v && (t == u || t == v) {
            if pre.threads[t].pc == p.rescale_pc + 1 {
                lemma_pair_agree(
                    ctx,
                    pre,
                    post,
                    (g, g2),
                    (
                        t,
                        if t == u {
                            v
                        } else {
                            u
                        },
                    ),
                    r,
                );
            } else {
                lemma_retained_pair(ctx, pre, post, (g, g2), t, r);
            }
        }
    }
}

} // verus!
