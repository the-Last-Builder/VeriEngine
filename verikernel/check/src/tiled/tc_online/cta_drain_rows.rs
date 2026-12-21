//! Output rows owned by a warp cannot be changed by a later score update.
use super::cta_ctx::*;
use super::cta_drain_inv::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_clocks::*;
use super::cta_rescaling_publish::*;
use super::cta_rescaling_scores::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_warp_rows(ctx: TcCtaCtx, g: TcCtaGhost, h: TcCtaGhost, t: int, i: int, u: int)
    requires
        ctx.wf(),
        score_update(ctx, g, h, t, i),
        g.row_scores.len() == ctx.geo().br,
        0 <= u < ctx.n_threads(),
        t / 32 != u / 32,
    ensures
        forall|oi: int|
            0 <= oi < ctx.geo().o_reg_count() ==> #[trigger] h.row_scores[tc_o_row(ctx, u, oi)
                - ctx.q_cta_row0()] == g.row_scores[tc_o_row(ctx, u, oi) - ctx.q_cta_row0()],
{
    lemma_prologue_geo_facts(ctx);
    assert forall|oi: int|
        0 <= oi < ctx.geo().o_reg_count() implies #[trigger] h.row_scores[tc_o_row(ctx, u, oi)
        - ctx.q_cta_row0()] == g.row_scores[tc_o_row(ctx, u, oi) - ctx.q_cta_row0()] by {
        if tc_o_row(ctx, t, i) == tc_o_row(ctx, u, oi) {
            lemma_same_row_group(ctx, t, u, i, oi);
        }
        let row = tc_o_row(ctx, u, oi) - ctx.q_cta_row0();
        assert(0 <= row < g.row_scores.len());
    }
}

proof fn lemma_exited_rows(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        scalar_progress(ctx, pre, post, g, h, t),
    ensures
        forall|u: int, oi: int|
            0 <= u < ctx.n_threads() && post.threads[u].pc >= ctx.plan.pcs.loop_exit_pc && 0 <= oi
                < ctx.geo().o_reg_count() ==> #[trigger] h.row_scores[tc_o_row(ctx, u, oi)
                - ctx.q_cta_row0()] == g.row_scores[tc_o_row(ctx, u, oi) - ctx.q_cta_row0()],
{
    hide(tc_o_row);
    if h.row_scores == g.row_scores {
        return;
    }
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    reveal(tc_inv_threads);
    reveal(tc_inv_shapes);
    let p = ctx.plan.pcs;
    let i = choose|i: int| #[trigger] score_update(ctx, g, h, t, i);
    assert(tc_th_loop_ok(ctx, pre, g, t));
    assert(g.th[t].iter < ctx.num_iters());
    assert(tc_warp_phase(p, g.th[t].iter, pre.threads[t].pc) < 8 * ctx.num_iters());
    assert forall|u: int, oi: int|
        0 <= u < ctx.n_threads() && post.threads[u].pc >= p.loop_exit_pc && 0 <= oi
            < ctx.geo().o_reg_count() implies #[trigger] h.row_scores[tc_o_row(ctx, u, oi)
        - ctx.q_cta_row0()] == g.row_scores[tc_o_row(ctx, u, oi) - ctx.q_cta_row0()] by {
        assert(post.threads[u] == pre.threads[u]);
        assert(tc_th_epi_ok(ctx, pre, g, u));
        if t / 32 == u / 32 {
            lemma_rescaling_same_phase(ctx, pre, g, t, u);
            assert(tc_warp_phase(p, g.th[u].iter, pre.threads[u].pc) == 8 * ctx.num_iters());
        }
        lemma_warp_rows(ctx, g, h, t, i, u);
    }
}

pub proof fn lemma_tc_scalar_epi_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        scalar_progress(ctx, pre, post, g, h, t),
        tc_cta_inv(ctx, post, h),
    ensures
        tc_epi_local_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_epi_layout(ctx);
    lemma_exited_rows(ctx, pre, post, g, h, t);
    reveal(tc_inv_shapes);
    assert(!(g.q_phase is ReusedForO)) by {
        reveal(tc_epi_local_inv);
    }
    let p = ctx.plan.pcs;
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let pc = (#[trigger] pre.threads[u]).pc;
        if pc < p.loop_exit_pc {
            post.threads[u].pc <= p.loop_exit_pc
        } else {
            post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u] && h.th[u]
                == g.th[u]
        }
    } by {
        if t != u {
            assert(post.threads[u] == pre.threads[u]);
        }
    }
    lemma_epi_local_frame(ctx, pre, post, g, h);
}

pub proof fn lemma_tc_shuffle_epi_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    w: int,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        0 <= w < ctx.n_threads() / 32,
        shuffle_frame(ctx, pre, post, w),
        h == shuffle_ghost(ctx, pre, g, w),
        tc_cta_inv(ctx, post, h),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
            w,
            pre.threads[32 * w].pc,
        ),
    ensures
        tc_epi_local_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    let p = ctx.plan.pcs;
    let b = 32 * w;
    let pc = pre.threads[b].pc;
    assert(pc < p.stage2_pc);
    assert(!(g.q_phase is ReusedForO)) by {
        reveal(tc_epi_local_inv);
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let a = (#[trigger] pre.threads[u]).pc;
        if a < p.loop_exit_pc {
            post.threads[u].pc <= p.loop_exit_pc
        } else {
            post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u] && h.th[u]
                == g.th[u]
        }
    } by {
        if b <= u < b + 32 {
            assert(pre.threads[b + (u - b)].pc == pc);
            assert(post.threads[b + (u - b)].pc == pc + 1);
        } else {
            assert(u / 32 != w);
            assert(post.ideal_regs[u] == pre.ideal_regs[u]) by {
                reveal(cta_step_warp);
            }
        }
    }
    lemma_epi_local_frame(ctx, pre, post, g, h);
}

} // verus!
