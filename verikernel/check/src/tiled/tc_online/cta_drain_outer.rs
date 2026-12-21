//! Preserving the matrix stages when other instructions execute.
use super::cta_ctx::*;
use super::cta_drain_clocks::*;
use super::cta_drain_inv::*;
use super::cta_drain_phase::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma::*;
use super::cta_mma_plan::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_ring_plan::*;
use super::cta_wgmma::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_unchanged(
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
) -> bool {
    &&& post.threads[t] == pre.threads[t] && post.ideal_regs[t] == pre.ideal_regs[t]
    &&& post.packed_regs[t] == pre.packed_regs[t] && h.th[t] == g.th[t]
}

pub open spec fn tc_outer_lane(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
) -> bool {
    let p = ctx.plan.pcs;
    let a = pre.threads[t].pc;
    let b = post.threads[t].pc;
    let i = g.th[t].iter;
    let j = h.th[t].iter;
    ||| tc_unchanged(pre, post, g, h, t)
    ||| i == j && a < p.loop_hdr_pc && b <= p.loop_hdr_pc && i == 0
    ||| i == j && p.loop_hdr_pc <= a < p.stage1_pc && p.loop_hdr_pc <= b <= p.stage1_pc
    ||| i == j && a == p.loop_hdr_pc + 2 && b == p.loop_exit_pc && i == ctx.num_iters()
    ||| j == i + 1 && a == p.loop_latch_pc + 1 && b == p.loop_hdr_pc
    ||| i == j && p.advance_pc <= a < p.loop_latch_pc + 1 && b == a + 1
    ||| i == j && p.loop_exit_pc <= a && b == a + 1
    ||| i == j && p.scale_pc <= a < b <= p.stage2_pc && (b == p.stage2_pc ==> {
        &&& ctx.geo().backend == TcBackend::Wgmma ==> tc_hopper_s2_entry_ok(ctx, post, h, t)
        &&& ctx.geo().backend == TcBackend::MmaSync ==> mma_s2_entry_ok(ctx, post, h, t)
    })
}

pub open spec fn tc_outer(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
) -> bool {
    &&& tc_full_cta_inv(ctx, pre, g) && tc_cta_inv(ctx, post, h) && tc_step(ctx, pre, post)
    &&& tc_rescaling_local_inv(ctx, post, h) && active_scores_unchanged(ctx, post, g, h)
    &&& !(h.q_phase is ReusedForO) && h.vt == g.vt
    &&& (forall|s: nat|
        s < ctx.geo().stages && (#[trigger] g.slots[s as int]) is Readable ==> h.slots[s as int]
            == g.slots[s as int])
    &&& (forall|t: int|
        0 <= t < ctx.n_threads() ==> #[trigger] tc_outer_lane(ctx, pre, post, g, h, t))
    &&& (ctx.geo().backend == TcBackend::Wgmma ==> tc_clock_frame(ctx, pre, post))
}

proof fn lemma_post_barriers(ctx: TcCtaCtx, post: CtaState, h: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, post, h),
        tc_phase_ok(post),
        !(h.q_phase is ReusedForO),
    ensures
        forall|t: int|
            0 <= t < ctx.n_threads() ==> {
                let pc = (#[trigger] post.threads[t]).pc;
                &&& (pc >= ctx.plan.pcs.loop_hdr_pc || h.th[t].q_waited) ==> h.q_phase is Ready
                &&& pc > ctx.plan.pcs.bar0_pc ==> post.threads[0].pc > (ctx.plan.pcs.bar0_pc
                    - 2) as nat
            },
        forall|s: nat|
            s < ctx.geo().stages && (#[trigger] h.slots[s as int]) is Readable
                ==> post.barriers.dom().contains(ctx.empty_bar_addr(s))
                && post.barriers[ctx.empty_bar_addr(s)].observed,
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_barriers);
    reveal(tc_inv_threads);
    reveal(tc_inv_shapes);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let pc = (#[trigger] post.threads[t]).pc;
        &&& (pc >= ctx.plan.pcs.loop_hdr_pc || h.th[t].q_waited) ==> h.q_phase is Ready
        &&& pc > ctx.plan.pcs.bar0_pc ==> post.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat
    } by {
        assert(tc_bar_thread_ok(ctx, post, h, t));
        let a = ctx.q_bar_addr();
        if h.th[t].q_waited {
            assert(post.consumer_cursor[t].dom().contains(a));
            assert(post.barriers[a].generation >= 1);
        }
        if post.threads[t].pc > ctx.plan.pcs.bar0_pc {
            assert(post.bar_epoch[t] > 0);
            assert(post.bar_epoch[0] > 0);
        }
    }
}

#[verifier::rlimit(30)]
pub proof fn lemma_outer_mma(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
)
    requires
        tc_outer(ctx, pre, post, g, h),
        ctx.geo().backend == TcBackend::MmaSync,
    ensures
        tc_mma_local_inv(ctx, post, h),
{
    lemma_mma_ctx_facts(ctx);
    lemma_ring_layout(ctx);
    lemma_rescaling_plan(ctx);
    lemma_tc_phase_step(ctx, pre, post);
    lemma_post_barriers(ctx, post, h);
    reveal(tc_mma_local_inv);
    reveal(mma_global_inv);
    lemma_phase_clock_step(ctx, pre, post);
    let p = ctx.plan.pcs;
    assert forall|t: int| 0 <= t < 128 implies {
        let a = (#[trigger] pre.threads[t]).pc;
        let b = post.threads[t].pc;
        &&& tc_outer_lane(ctx, pre, post, g, h, t)
        &&& (p.stage2_pc <= b <= p.arrive_ce_pc && tc_unchanged(pre, post, g, h, t) ==> {
            let s = tc_c_slot(ctx.geo().stages as nat, h.th[t].iter);
            h.slots[s as int] == g.slots[s as int]
        })
        &&& (p.stage2_pc <= b <= p.arrive_ce_pc ==> forall|k: int|
            0 <= k < 4 ==> {
                let u = 4 * (t / 4) + k;
                p.stage2_pc <= (#[trigger] post.threads[4 * (t / 4) + k]).pc <= p.arrive_ce_pc
                    ==> h.th[u].o_tile[0].p_bf16 == h.th[t].o_tile[0].p_bf16
                    && h.th[u].o_tile[2].p_bf16 == h.th[t].o_tile[2].p_bf16
                    && h.th[u].o_tile[0].m_new_ideal == h.th[t].o_tile[0].m_new_ideal
                    && h.th[u].o_tile[2].m_new_ideal == h.th[t].o_tile[2].m_new_ideal
            })
    } by {
        if p.stage2_pc <= post.threads[t].pc <= p.arrive_ce_pc {
            lemma_rescaling_group_agreement(ctx, post, h, t);
            if tc_unchanged(pre, post, g, h, t) {
                reveal(mma_th_s2_inv);
                reveal(mma_s2_entry_ok);
                let s = tc_c_slot(ctx.geo().stages as nat, h.th[t].iter);
                assert(s < ctx.geo().stages);
                assert(g.slots[s as int] is Readable);
            }
        }
    }
    assert(mma_local_frame_ok(ctx, pre, post, g, h)) by {
        reveal(mma_local_frame_ok);
    }
    lemma_mma_local_frame(ctx, pre, post, g, h);
}

#[verifier::rlimit(35)]
pub proof fn lemma_outer_wgmma(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
)
    requires
        tc_outer(ctx, pre, post, g, h),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        tc_wgmma_local_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_hopper_pcs_order(ctx);
    lemma_ring_layout(ctx);
    lemma_rescaling_plan(ctx);
    lemma_tc_phase_step(ctx, pre, post);
    lemma_post_barriers(ctx, post, h);
    lemma_phase_clock_step(ctx, pre, post);
    let n = ctx.n_threads();
    let p = ctx.plan.pcs;
    let ops = tc_wgmma_ops_per_iter(ctx.geo());
    let lp = &ctx.plan.lp;
    reveal(tc_inv_shapes);
    assert forall|t: int| 0 <= t < n implies {
        let a = pre.threads[t].pc;
        let b = (#[trigger] post.threads[t]).pc;
        &&& tc_outer_lane(ctx, pre, post, g, h, t)
        &&& (b != a || h.th[t].iter != g.th[t].iter) ==> {
            &&& !hopper_pc(ctx, a)
            &&& !hopper_pc(ctx, b) || b == p.stage1_pc || b == p.stage2_pc
            &&& h.th[t].iter >= g.th[t].iter
            &&& a >= p.loop_exit_pc ==> b >= p.loop_exit_pc
            &&& lp.vt_bar_post_pc < b < p.loop_exit_pc ==> h.th[t].iter == g.th[t].iter
                && lp.vt_bar_post_pc < a < p.loop_exit_pc
            &&& lp.vt_start_pc <= a <= lp.wgmma_wait_s2_pc ==> lp.vt_start_pc <= b
                <= lp.wgmma_wait_s2_pc
            &&& b == p.stage2_pc ==> tc_hopper_s2_entry_ok(ctx, post, h, t)
        }
        &&& tc_wg_epoch_of(ctx, g.th[t].iter, a) == tc_wg_epoch_of(ctx, h.th[t].iter, b)
    } by {
        let i = g.th[t].iter;
        assert(tc_outer_lane(ctx, pre, post, g, h, t));
        let a = pre.threads[t].pc;
        let b = post.threads[t].pc;
        if a == p.loop_latch_pc + 1 {
            assert(tc_wg_sub_epoch(ctx, a) == ops);
        }
        if a < p.stage1_pc {
            assert(tc_wg_sub_epoch(ctx, a) == 0);
        }
        if p.scale_pc <= a < p.stage2_pc {
            assert(tc_wg_sub_epoch(ctx, a) == tc_wg_sub_epoch(ctx, p.stage2_pc as nat));
        }
        assert((i + 1) * ops == i * ops + ops) by (nonlinear_arith);
        assert(0 * ops == 0) by (nonlinear_arith);
    }
    assert forall|t: int, u: int, i: int, j: int|
        #![trigger h.th[t].p_bf16[i],h.th[u].o_tile[j]]
        0 <= t < n && 0 <= u < n && t / 128 == u / 128 && 0 <= i < 32 && 0 <= j
            < ctx.geo().o_reg_count() && post.threads[t].pc == p.stage2_pc && post.threads[u].pc
            == p.stage2_pc && h.th[t].iter == h.th[u].iter && tc_o_row(ctx, t, i) == tc_o_row(
            ctx,
            u,
            j,
        ) implies {
        &&& h.th[t].p_bf16[i] == h.th[u].o_tile[j].p_bf16[tc_s_col(ctx, t, i)]
        &&& (if i % 4 < 2 {
            h.th[t].o_tile[0].m_new_ideal
        } else {
            h.th[t].o_tile[2].m_new_ideal
        }) == h.th[u].o_tile[j].m_new_ideal
    } by {
        lemma_rescaling_stage2_rows(ctx, post, h, t, u, (i, j));
    }
    assert forall|s: nat| s < ctx.geo().stages implies {
        &&& (g.slots[s as int] is Readable ==> h.slots[s as int] == g.slots[s as int])
        &&& ((#[trigger] h.slots[s as int]) is Readable ==> post.barriers[ctx.empty_bar_addr(
            s,
        )].observed)
    } by {}
    assert(wgmma_frame_hyps(ctx, pre, post, g, h)) by {
        reveal(tc_clock_frame);
        reveal(wgmma_frame_hyps);
    }
    lemma_wgmma_local_frame(ctx, pre, post, g, h);
}

} // verus!
