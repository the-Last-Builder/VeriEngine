//! A minimum lane at a synchronous matrix instruction meets its entire warp.
use super::cta_ctx::*;
use super::cta_drain_epoch::*;
use super::cta_drain_inv::*;
use super::cta_drain_mma::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma::*;
use super::cta_mma_plan::*;
use super::cta_wgmma::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_later_epoch(ctx: TcCtaCtx, i: nat, a: nat, j: nat, b: nat)
    requires
        ctx.plan.pcs.loop_hdr_pc <= a < ctx.plan.pcs.loop_exit_pc,
        i < ctx.num_iters(),
        ctx.plan.pcs.loop_hdr_pc <= b,
        line_in_scope(ctx.lines()[a as int], CollectiveScope::Warp),
        i < j || (i == j && a < b),
    ensures
        tc_thread_warp_epoch(ctx, i, a) < tc_thread_warp_epoch(ctx, j, b),
{
    let exit = ctx.plan.pcs.loop_exit_pc as nat;
    let per = tc_warp_coll_count(ctx, exit);
    assert(tc_warp_coll_count(ctx, a + 1) == tc_warp_coll_count(ctx, a) + 1) by {
        reveal(tc_warp_coll_count);
    }
    lemma_tc_count_mono(ctx, a + 1, exit);
    if b >= exit || j > i {
        let k = if b >= exit {
            ctx.num_iters()
        } else {
            j
        };
        assert(i * per + per <= k * per) by (nonlinear_arith)
            requires
                k > i,
                per >= 0,
        ;
    } else {
        lemma_tc_count_mono(ctx, a + 1, b);
    }
}

pub proof fn lemma_tc_mma_ready(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_full_cta_inv(ctx, pre, g),
        tc_is_min_thread(ctx, pre, g, t),
        ctx.geo().backend == TcBackend::MmaSync,
        mma_in_range(ctx.plan.pcs, pre.threads[t].pc),
    ensures
        tc_mma_ready(ctx, pre, t),
{
    lemma_mma_ctx_facts(ctx);
    let pc = pre.threads[t].pc;
    if !mma_pc_is_warp(ctx, pc) {
        return;
    }
    lemma_mma_line_scope(ctx, pc);
    reveal(tc_inv_threads);
    reveal(tc_warp_epoch_ok);
    let b = 32 * (t / 32);
    assert(tc_th_loop_ok(ctx, pre, g, t));
    assert(pre.threads[b + (t - b)].pc == pc);
    assert(tc_thread_warp_epoch(ctx, g.th[t].iter, pc) == tc_thread_warp_epoch(
        ctx,
        g.th[b].iter,
        pre.threads[b].pc,
    ));
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] pre.threads[32 * (t / 32) + l]).pc
        == pc by {
        let u = b + l;
        if pre.threads[u].pc < ctx.plan.pcs.loop_hdr_pc {
            assert(tc_th_prologue_ok(ctx, pre, g, u));
            assert(false);
        }
        if pre.threads[u].pc != pc {
            lemma_later_epoch(ctx, g.th[t].iter, pc, g.th[u].iter, pre.threads[u].pc);
        }
    }
}

} // verus!
