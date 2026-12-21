//! Shared CTA state across a single-lane arithmetic or mask instruction.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_scores::*;
use super::cta_wgmma_seq::*;
use super::types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

pub open spec fn scalar_ghost_frame(ctx: TcCtaCtx, g: TcCtaGhost, g2: TcCtaGhost, t: int) -> bool {
    let a = g.th[t];
    let b = g2.th[t];
    &&& g2.th.len() == ctx.n_threads()
    &&& (forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> #[trigger] g2.th[u] == g.th[u])
    &&& b.iter == a.iter && b.q_waited == a.q_waited
    &&& b.slot_laps == a.slot_laps && b.empty_laps == a.empty_laps
    &&& b.s1_dots == a.s1_dots && b.o_acc == a.o_acc
    &&& b.s_scaled.len() == a.s_scaled.len() && b.p_f32.len() == a.p_f32.len()
    &&& b.p_bf16.len() == a.p_bf16.len() && b.o_tile.len() == a.o_tile.len()
    &&& b.o_norm_f32 == a.o_norm_f32 && b.o_out_bf16 == a.o_out_bf16
}

pub open spec fn rescaling_scalar_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
) -> bool {
    let p = ctx.plan.pcs;
    let a = g.th[t];
    let b = g2.th[t];
    &&& cta_nonbranch_frame(pre, post, t)
    &&& rescaling_in_range(p, pre.threads[t].pc)
    &&& pre.threads[t].pc < post.threads[t].pc <= p.stage2_pc
    &&& tc_warp_phase(p, a.iter, pre.threads[t].pc) == tc_warp_phase(p, b.iter, post.threads[t].pc)
    &&& spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
        post.threads[t],
        &ctx.p,
    )
    &&& post.threads[t].mem == pre.threads[t].mem
    &&& g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi
    &&& scalar_ghost_frame(ctx, g, g2, t)
    &&& (g2.row_scores == g.row_scores || (pre.threads[t].pc < p.max_shfl0_pc && post.threads[t].pc
        <= p.max_shfl0_pc && exists|i: int| #[trigger] score_update(ctx, g, g2, t, i)))
}

proof fn lemma_score_shapes(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, g2: TcCtaGhost, t: int)
    requires
        tc_inv_shapes(ctx, pre, g),
        g2.row_scores == g.row_scores || (exists|i: int| #[trigger] score_update(ctx, g, g2, t, i)),
    ensures
        g2.row_scores.len() == ctx.geo().br,
        forall|r: int|
            0 <= r < ctx.geo().br ==> {
                &&& (#[trigger] g2.row_scores[r]).len() == ctx.kv_limit()
                &&& forall|j: int|
                    0 <= j < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
                        ctx.geo().feat_dim,
                        ctx.row_dot(ctx.q_cta_row0() + r, j),
                        g2.row_scores[r][j],
                    )
            },
{
    reveal(tc_inv_shapes);
    if g2.row_scores != g.row_scores {
        let i = choose|i: int| #[trigger] score_update(ctx, g, g2, t, i);
        let r0 = tc_o_row(ctx, t, i) - ctx.q_cta_row0();
        let j0 = (g.th[t].iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
        assert forall|r: int| 0 <= r < ctx.geo().br implies {
            &&& (#[trigger] g2.row_scores[r]).len() == ctx.kv_limit()
            &&& forall|j: int|
                0 <= j < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
                    ctx.geo().feat_dim,
                    ctx.row_dot(ctx.q_cta_row0() + r, j),
                    g2.row_scores[r][j],
                )
        } by {
            touch(g.row_scores[r]);
            assert forall|j: int| 0 <= j < ctx.kv_limit() implies #[trigger] tc_scaled_score(
                ctx.geo().feat_dim,
                ctx.row_dot(ctx.q_cta_row0() + r, j),
                g2.row_scores[r][j],
            ) by {
                if r != r0 || j != j0 {
                    assert(g2.row_scores[r][j] == g.row_scores[r][j]);
                    assert(tc_scaled_score(
                        ctx.geo().feat_dim,
                        ctx.row_dot(ctx.q_cta_row0() + r, j),
                        g.row_scores[r][j],
                    ));
                }
            }
        }
    }
}

pub proof fn lemma_rescaling_shapes(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        rescaling_scalar_frame(ctx, pre, post, g, g2, t),
    ensures
        tc_inv_shapes(ctx, post, g2),
{
    lemma_rescaling_plan(ctx);
    lemma_score_shapes(ctx, pre, g, g2, t);
    reveal(tc_inv_shapes);
    let a = pre.threads[t].pc;
    let b = post.threads[t].pc;
    let i = g.th[t].iter;
    touch(pre.threads[t]);
    assert(tc_bar_epoch_of(ctx, i, b) == tc_bar_epoch_of(ctx, i, a));
    assert(tc_hist_of(ctx, i, b, CollectiveScope::Block) == tc_hist_of(
        ctx,
        i,
        a,
        CollectiveScope::Block,
    ));
    assert(tc_hist_of(ctx, i, b, CollectiveScope::Warp) == tc_hist_of(
        ctx,
        i,
        a,
        CollectiveScope::Warp,
    ));
    assert(tc_hist_of(ctx, i, b, CollectiveScope::Warpgroup) == tc_hist_of(
        ctx,
        i,
        a,
        CollectiveScope::Warpgroup,
    ));
}

pub proof fn lemma_rescaling_shared_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_rescaling_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        rescaling_scalar_frame(ctx, pre, post, g, g2, t),
    ensures
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2),
        tc_inv_pending(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
        active_scores_unchanged(ctx, post, g, g2),
{
    lemma_rescaling_shapes(ctx, pre, post, g, g2, t);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_rescaling_plan(ctx);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()) by {
        reveal(tc_inv_shapes);
    }
    lemma_tc_barriers_cong(ctx, pre, post, g, g2);
    lemma_tc_smem_cong(ctx, pre, post, g, g2);
    lemma_tc_pending_cong(ctx, pre, post, g, g2);
    lemma_tc_events_cong(ctx, pre, post, g, g2);
    if g2.row_scores != g.row_scores {
        lemma_rescaling_active_scores(ctx, pre, post, g, g2, t);
    }
}

} // verus!
