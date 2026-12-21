//! Vector clocks and warpgroup retirement after the second wait.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_s2_effect::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_s2_wait::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_s2_wait_global(
    ctx: TcCtaCtx,
    pre: CtaState,
    next: CtaState,
    g: TcCtaGhost,
    wg: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc
                == ctx.plan.lp.wgmma_wait_s2_pc as nat,
        hopper_wg_env(ctx).step_wg(pre, next, wg, ctx.plan.lp.wgmma_wait_s2_pc as nat),
        tc_inv_shapes(ctx, next, s2_wait_ghost(ctx, g, wg)),
        g.q_phase is Ready,
    ensures
        tc_hopper_global_ok(ctx, next, s2_wait_ghost(ctx, g, wg)),
{
    hide(tc_o_row);
    hide(tc_o_col);
    hide(TcCtaCtx::row_vecs);
    hide(Samples::fold);
    hide(tc_hopper_wg_ok);
    hide(tc_vt_strip_lane_ok);
    hide(tc_vt_loaded_tile_ok);
    hide(tc_swz_half_addr);
    hide(s2_next_acc);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_extract_s2_valid(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.lp.wgmma_wait_s2_pc as nat;
    let leader = 128 * wg;
    let o_len = geo.o_reg_count() as int;
    let d_set = regf32_seq_set(ctx.plan.regs.o_regs@);
    let wgc = tc_wgmma_ops_per_iter(geo);
    lemma_wg_same_iter(ctx, pre, g, wg, pc);
    assert(cta_state_shapes(pre, n) && g.th.len() == n) by {
        reveal(tc_inv_shapes);
    }
    let post = lemma_wg_step_wait0(hopper_wg_env(ctx), pre, wg, pc);
    let cutoff = pre.next_wgmma_group[wg];
    let iter = g.th[leader].iter;
    lemma_s2_retire_effect(ctx, pre, g, wg);
    let g2 = s2_wait_ghost(ctx, g, wg);
    lemma_wg_pending_retire(pre.pending_wgmmas, wg as nat, cutoff, wg as nat);
    let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
    touch(wgp[3]);
    assert(next == post);
    lemma_hopper_arena_disjoint(ctx);
    lemma_hopper_bars_disjoint_arena(ctx);
    reveal(tc_wgmma_local_inv);
    touch(pre.threads[leader + 0]);
    touch(post.vclock[leader + 0]);
    assert(tc_hopper_global_ok(ctx, post, g2)) by {
        assert forall|a: int, r: nat| #[trigger]
            post.smem_last_reads.dom().contains(a)
                && #[trigger] post.smem_last_reads[a].dom().contains(r) implies (r as int) < n
            && post.smem_last_reads[a][r] <= post.vclock[r as int][r as int] by {
            if r != leader as nat {
                assert(pre.smem_last_reads.dom().contains(a)
                    && pre.smem_last_reads[a].dom().contains(r));
            }
        }
        if geo.n_wgs == 1 {
            assert forall|t: int, a: int|
                0 <= t < 128 && ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int)
                    * 128 implies #[trigger] smem_byte_writable(
                post.vclock[t],
                post.tma_acquired[t],
                post,
                a,
                false,
            ) by {
                touch(pre.threads[0]);
                assert(!post.smem_unpublished_generic.dom().contains(a)
                    && !post.smem_tma_sync.dom().contains(a));
                assert forall|mb: int| #[trigger] post.barriers.dom().contains(mb) implies !(mb <= a
                    < mb + 8) by {
                    reveal(tc_inv_barriers);
                    if mb != ctx.q_bar_addr() {
                        let si = choose|si: nat|
                            #![trigger ctx.full_bar_addr(si)]
                            #![trigger ctx.empty_bar_addr(si)]
                            si < geo.stages && (mb == ctx.full_bar_addr(si) || mb
                                == ctx.empty_bar_addr(si));
                        touch(ctx.full_bar_addr(si));
                    }
                }
                if post.smem_last_write.dom().contains(a) {
                    let (w, wclk) = pre.smem_last_write[a];
                    assert((w as int) < 128 && wclk <= pre.vclock[w as int][w as int]);
                    touch(post.vclock[0 + t][w as int]);
                    touch(pre.vclock[w as int][w as int]);
                }
                if post.smem_last_reads.dom().contains(a) {
                    assert forall|r: nat| #[trigger]
                        post.smem_last_reads[a].dom().contains(r) implies (r as int) < 128
                        && post.vclock[t][r as int] >= post.smem_last_reads[a][r] by {
                        if r == 0nat {
                            touch(post.vclock[0 + t]);
                        } else {
                            assert(pre.smem_last_reads.dom().contains(a)
                                && pre.smem_last_reads[a].dom().contains(r));
                            touch(post.vclock[0 + t][r as int]);
                            touch(pre.vclock[r as int][r as int]);
                        }
                    }
                }
            }
        }
    }
}

pub(super) proof fn lemma_s2_wait_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    next: CtaState,
    g: TcCtaGhost,
    wg: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc
                == ctx.plan.lp.wgmma_wait_s2_pc as nat,
        hopper_wg_env(ctx).step_wg(pre, next, wg, ctx.plan.lp.wgmma_wait_s2_pc as nat),
        tc_inv_shapes(ctx, next, s2_wait_ghost(ctx, g, wg)),
        tc_hopper_global_ok(ctx, next, s2_wait_ghost(ctx, g, wg)),
    ensures
        tc_wgmma_local_inv(ctx, next, s2_wait_ghost(ctx, g, wg)),
{
    hide(tc_o_row);
    hide(tc_o_col);
    hide(TcCtaCtx::row_vecs);
    hide(Samples::fold);
    hide(tc_hopper_global_ok);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_vt_strip_lane_ok);
    hide(tc_vt_loaded_tile_ok);
    hide(tc_swz_half_addr);
    hide(s2_next_acc);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_extract_s2_valid(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.lp.wgmma_wait_s2_pc as nat;
    let leader = 128 * wg;
    let o_len = geo.o_reg_count() as int;
    let d_set = regf32_seq_set(ctx.plan.regs.o_regs@);
    let wgc = tc_wgmma_ops_per_iter(geo);
    lemma_wg_same_iter(ctx, pre, g, wg, pc);
    assert(cta_state_shapes(pre, n) && g.th.len() == n) by {
        reveal(tc_inv_shapes);
    }
    let post = lemma_wg_step_wait0(hopper_wg_env(ctx), pre, wg, pc);
    let cutoff = pre.next_wgmma_group[wg];
    let iter = g.th[leader].iter;
    lemma_s2_retire_effect(ctx, pre, g, wg);
    let g2 = s2_wait_ghost(ctx, g, wg);
    lemma_wg_pending_retire(pre.pending_wgmmas, wg as nat, cutoff, wg as nat);
    let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
    touch(wgp[3]);
    assert(next == post);
    assert(tc_wgmma_local_inv(ctx, post, g2)) by {
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[leader + 0]);
        assert(tc_hopper_vt_ok(ctx, post, g2)) by {
            touch(pre.threads[0]);
            touch(pre.threads[leader + 0]);
            assert forall|t: int| 0 <= t < n implies !(ctx.plan.lp.vt_start_pc as nat <= (
            #[trigger] post.threads[t]).pc <= ctx.plan.lp.vt_bar_post_pc as nat) && ((
            ctx.plan.lp.vt_bar_post_pc as nat) < post.threads[t].pc
                < ctx.plan.pcs.loop_exit_pc as nat ==> g2.th[t].iter == g2.vt.iter) by {
                touch(pre.threads[t]);
                if leader <= t < leader + 128 {
                    touch(pre.threads[leader + (t - leader)]);
                }
            }
        }
        assert forall|wg2: int| 0 <= wg2 < geo.n_wgs as int implies #[trigger] tc_hopper_wg_ok(
            ctx,
            post,
            g2,
            wg2,
        ) by {
            if wg2 == wg {
                assert(tc_hopper_wg_ok(ctx, pre, g, wg));
                let sub1 = tc_wg_sub_epoch(ctx, pc + 1);
                assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int))
                    by (nonlinear_arith);
                lemma_mod_multiples_vanish(iter as int, sub1 as int, wgc as int);
                assert(sub1 == wgc);
                lemma_mod_self_0(wgc as int);
                touch(pre.threads[leader + 0]);
                touch(post.threads[leader + 0]);
                assert forall|lt: int|
                    #![trigger post.threads[leader + lt]]
                    0 <= lt < 128 implies tc_wg_epoch_of(
                    ctx,
                    g2.th[leader + lt].iter,
                    post.threads[leader + lt].pc,
                ) == tc_wg_epoch_of(ctx, iter, pc + 1) by {
                    touch(pre.threads[leader + lt]);
                    touch(pre.wg_branch_history[leader + lt]);
                }
            } else {
                lemma_wg_pending_retire(pre.pending_wgmmas, wg as nat, cutoff, wg2 as nat);
                lemma_hopper_wg_other_preserved(ctx, pre, post, g, g2, wg2);
            }
        }
    }
}

} // verus!
