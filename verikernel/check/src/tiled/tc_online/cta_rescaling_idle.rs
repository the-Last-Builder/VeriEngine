//! Preserve score fragments and maxima in a lane which did not execute the scalar instruction.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_rescaling::*;
use super::cta_rescaling_early_history::*;
use super::cta_rescaling_joined::*;
use super::cta_rescaling_max_exec::*;
use super::cta_rescaling_other::*;
use super::cta_rescaling_product::*;
use super::cta_rescaling_score_exec::*;
use super::cta_rescaling_scores::*;
use super::cta_rescaling_sum_source::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn idle_lane(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int) -> bool {
    let pc = x.th.pc;
    let p = ctx.plan.pcs;
    let bc = ctx.geo().bc as nat;
    &&& y == (RescalingLane { row_scores: y.row_scores, ..x })
    &&& lane_scores_same(ctx, x, y, t)
    &&& (p.max_shfl0_pc < pc < p.stage2_pc ==> forall|k: int|
        #![trigger tc_o_row(ctx,t,k)]
        {
            let r = tc_o_row(ctx, t, k) - ctx.q_cta_row0();
            &&& (pc <= p.sum_shfl0_pc ==> x.row_scores[r] == y.row_scores[r])
            &&& (forall|j: int|
                #![trigger x.row_scores[r][j]]
                #![trigger y.row_scores[r][j]]
                x.gt.iter * bc <= j < (x.gt.iter + 1) * bc ==> x.row_scores[r][j]
                    == y.row_scores[r][j])
        })
}

pub proof fn lemma_idle_lane(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    gg: (TcCtaGhost, TcCtaGhost),
    t: int,
    u: int,
)
    requires
        early_progress(ctx, pre, post, gg.0, gg.1, t),
        0 <= u < ctx.n_threads(),
        t != u,
    ensures
        idle_lane(ctx, rescaling_lane(pre, gg.0, u), rescaling_lane(post, gg.1, u), u),
{
    lemma_rescaling_plan(ctx);
    reveal(tc_inv_shapes);
    let (g, g2) = gg;
    let p = ctx.plan.pcs;
    let x = rescaling_lane(pre, g, u);
    let y = rescaling_lane(post, g2, u);
    let pc = x.th.pc;
    touch((g2.th[u], post.threads[u]));
    assert(y == (RescalingLane { row_scores: y.row_scores, ..x }));
    if g2.row_scores == g.row_scores {
        return;
    }
    let i = choose|i: int| #[trigger] score_update(ctx, g, g2, t, i);
    lemma_other_lane_scores(ctx, g, g2, t, i, u);
    let bc = ctx.geo().bc as nat;
    if p.max_shfl0_pc < pc < p.stage2_pc {
        if t / 32 == u / 32 {
            lemma_rescaling_same_phase(ctx, pre, g, t, u);
            assert(x.gt.iter + 1 == g.th[t].iter && pc > p.sum_shfl1_pc + 2);
        }
        assert forall|k: int| #![trigger tc_o_row(ctx,u,k)] true implies {
            let r = tc_o_row(ctx, u, k) - ctx.q_cta_row0();
            &&& (pc <= p.sum_shfl0_pc ==> x.row_scores[r] == y.row_scores[r])
            &&& (forall|j: int|
                #![trigger x.row_scores[r][j]]
                #![trigger y.row_scores[r][j]]
                x.gt.iter * bc <= j < (x.gt.iter + 1) * bc ==> x.row_scores[r][j]
                    == y.row_scores[r][j])
        } by {
            if tc_o_row(ctx, t, i) == tc_o_row(ctx, u, k) {
                lemma_same_row_group(ctx, t, u, i, k);
                assert(0 <= tc_s_col(ctx, t, i));
                assert((x.gt.iter + 1) * bc <= weight_position(ctx, g, t, i));
            }
        }
    }
}

proof fn lemma_idle_domain(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    t: int,
    d: (int, int, int, int),
    m: Maximum,
)
    requires
        ctx.wf(),
        idle_lane(ctx, x, y, t),
        0 <= d.3 <= ctx.geo().s_reg_count(),
        (d.0 == t && d.1 == 1) || (ctx.plan.pcs.max_shfl0_pc < x.th.pc <= ctx.plan.pcs.sum_shfl0_pc
            && 4 * (t / 4) <= d.0 && d.0 + d.1 <= 4 * (t / 4) + 4),
    ensures
        maximum_over(ctx, x, max_domain(d.0, d.1, d.2, d.3), m) ==> maximum_over(
            ctx,
            y,
            max_domain(d.0, d.1, d.2, d.3),
            m,
        ),
{
    lemma_rescaling_plan(ctx);
    let s = max_domain(d.0, d.1, d.2, d.3);
    assert forall|k: (int, int)| #[trigger] s.contains(k) implies score_at(ctx, x, k) == score_at(
        ctx,
        y,
        k,
    ) by {
        if k.0 == t {
            touch(tc_s_col(ctx, t, k.1));
            assert(0 <= k.1 < ctx.geo().s_reg_count());
        } else {
            lemma_group_row(ctx, t, k.0, k.1);
            touch(tc_o_row(ctx, t, k.1));
        }
    }

}

pub proof fn lemma_idle_joined(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, rb: int)
    requires
        ctx.wf(),
        idle_lane(ctx, x, y, t),
        joined_max(ctx, x, t, rb),
        ctx.plan.pcs.max_shfl0_pc < x.th.pc <= ctx.plan.pcs.sum_shfl0_pc,
    ensures
        joined_max(ctx, y, t, rb),
{
    hide(maximum_over);
    reveal(joined_max);
    let m = choose|m: Maximum| #[trigger] joined_value(ctx, x, t, rb, m);
    lemma_idle_domain(ctx, x, y, t, (4 * (t / 4), 4, rb, ctx.geo().s_reg_count() as int), m);
    assert(joined_value(ctx, y, t, rb, m));
}

pub proof fn lemma_idle_s1(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int)
    requires
        ctx.wf(),
        idle_lane(ctx, x, y, t),
        lane_s1_ok(ctx, x, t),
    ensures
        lane_s1_ok(ctx, y, t),
{
    hide(maximum_over);
    hide(score_element);
    lemma_rescaling_plan(ctx);
    reveal(lane_s1_ok);
    if ctx.plan.pcs.scale_pc <= x.th.pc < ctx.plan.pcs.max_shfl0_pc {
        let k = x.th.pc as int - local_max_start(ctx);
        if k >= 0 {
            lemma_idle_domain(ctx, x, y, t, (t, 1, 0, k), maximum_reg(x, ctx.plan.lp.f_sc[0]));
            lemma_idle_domain(ctx, x, y, t, (t, 1, 1, k), maximum_reg(x, ctx.plan.lp.f_sc[1]));
        }
        assert forall|i: int|
            #![trigger ctx.plan.lp.s_regs@[i]]
            #![trigger score_element(ctx,y,t,i)]
            0 <= i < ctx.geo().s_reg_count() implies score_element(ctx, y, t, i) by {
            assert(score_element(ctx, x, t, i));
            touch(tc_s_col(ctx, t, i));
            reveal(score_element);
        }
        assert(lane_s1_ok(ctx, y, t));
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_idle_max(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int)
    requires
        ctx.wf(),
        idle_lane(ctx, x, y, t),
        lane_max_ok(ctx, x, t),
    ensures
        lane_max_ok(ctx, y, t),
{
    hide(maximum_over);
    hide(factor_row);
    lemma_rescaling_plan(ctx);
    reveal(lane_max_ok);
    let p = ctx.plan.pcs;
    let pc = x.th.pc;
    let n = ctx.geo().s_reg_count() as int;
    if p.max_shfl0_pc <= pc < p.ex2_pc {
        lemma_idle_domain(ctx, x, y, t, (t, 1, 0, n), maximum_reg(x, ctx.plan.lp.f_sc[0]));
        lemma_idle_domain(ctx, x, y, t, (t, 1, 1, n), maximum_reg(x, ctx.plan.lp.f_sc[1]));
        if pc > p.max_shfl0_pc {
            let a = t - t % 2 + 1 - t % 2;
            let b = 4 * (t / 4) + (t % 4 + 2) % 4;
            let rb = if pc < p.max_shfl1_pc {
                0int
            } else {
                1int
            };
            lemma_idle_domain(ctx, x, y, t, (a, 1, rb, n), maximum_reg(x, ctx.plan.lp.f_sc[2]));
            lemma_idle_domain(
                ctx,
                x,
                y,
                t,
                (2 * (t / 2), 2, rb, n),
                maximum_reg(x, ctx.plan.lp.f_sc[rb]),
            );
            lemma_idle_domain(
                ctx,
                x,
                y,
                t,
                (2 * (b / 2), 2, rb, n),
                maximum_reg(x, ctx.plan.lp.f_sc[2]),
            );
            lemma_idle_domain(
                ctx,
                x,
                y,
                t,
                (4 * (t / 4), 4, 0, n),
                maximum_reg(x, ctx.plan.lp.f_sc[0]),
            );
            lemma_idle_domain(
                ctx,
                x,
                y,
                t,
                (4 * (t / 4), 4, 1, n),
                maximum_reg(x, ctx.plan.lp.f_sc[1]),
            );
            if pc > p.rescale_pc {
                lemma_idle_joined(ctx, x, y, t, 0);
            }
            if pc > p.rescale_pc + 1 {
                lemma_idle_joined(ctx, x, y, t, 1);
            }
        }
        assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] product_cell(
            ctx,
            y,
            t,
            i,
        ) by {
            assert(product_cell(ctx, x, t, i));
            touch(tc_o_row(ctx, t, i));
        }
        if pc >= p.rescale_pc + 8 {
            assert forall|i: int|
                #![trigger ctx.plan.lp.s_regs@[i]]
                0 <= i < n implies spec_current_f(y.th, ctx.plan.lp.s_regs@[i]) == Ok(
                tc_masked_score_word(ctx, y, t, i),
            ) by {
                touch(tc_s_col(ctx, t, i));
            }
        }
        reveal(factor_row);
        assert(factor_row(ctx, y, 0) && factor_row(ctx, y, 1));
        if pc < p.max_shfl1_pc {
        } else {
        }
    }
}

} // verus!
