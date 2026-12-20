//! Warp collective counts across the loop back edge and the two reduction masks.
use super::cta_ctx::*;
use super::cta_drain_scope::*;
use super::cta_inv::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_scope::*;
use super::cta_ring_plan::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub open spec fn tc_warp_coll_count(ctx: TcCtaCtx, pc: nat) -> nat
    decreases pc,
{
    if pc == 0 {
        0
    } else {
        tc_warp_coll_count(ctx, (pc - 1) as nat) + if line_in_scope(
            ctx.lines()[pc - 1],
            CollectiveScope::Warp,
        ) {
            1nat
        } else {
            0nat
        }
    }
}

pub open spec fn tc_thread_warp_epoch(ctx: TcCtaCtx, iter: nat, pc: nat) -> nat {
    let p = ctx.plan.pcs;
    let count = tc_warp_coll_count(ctx, pc);
    let per_iter = tc_warp_coll_count(ctx, p.loop_exit_pc as nat);
    if pc < p.loop_hdr_pc {
        count
    } else if pc < p.loop_exit_pc {
        iter * per_iter + count
    } else {
        ctx.num_iters() * per_iter + (count - per_iter) as nat
    }
}

#[verifier::opaque]
pub open spec fn tc_warp_epoch_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    forall|w: int, l: int|
        0 <= w < ctx.n_threads() / 32 && 0 <= l < 32 ==> tc_thread_warp_epoch(
            ctx,
            g.th[32 * w + l].iter,
            (#[trigger] st.threads[32 * w + l]).pc,
        ) == tc_thread_warp_epoch(ctx, g.th[32 * w].iter, st.threads[32 * w].pc)
}

pub proof fn lemma_tc_count_mono(ctx: TcCtaCtx, a: nat, b: nat)
    requires
        a <= b,
    ensures
        tc_warp_coll_count(ctx, a) <= tc_warp_coll_count(ctx, b),
    decreases b,
{
    if a < b {
        lemma_tc_count_mono(ctx, a, (b - 1) as nat);
        reveal(tc_warp_coll_count);
    }
}

proof fn lemma_count_prefix(ctx: TcCtaCtx, b: nat)
    requires
        ctx.wf(),
        b <= ctx.plan.pcs.stage1_pc,
    ensures
        tc_warp_coll_count(ctx, b) == 0,
    decreases b,
{
    reveal(tc_warp_coll_count);
    if b > 0 {
        let a = (b - 1) as nat;
        lemma_count_prefix(ctx, a);
        if a < ctx.plan.pcs.loop_hdr_pc {
            lemma_tc_prologue_scope(ctx, a);
        } else {
            lemma_tc_ring_scope(ctx, a);
        }
    }
}

proof fn lemma_count_suffix(ctx: TcCtaCtx, a: nat, b: nat)
    requires
        ctx.wf(),
        ctx.plan.pcs.advance_pc <= a <= b <= ctx.plan.pcs.loop_exit_pc,
    ensures
        tc_warp_coll_count(ctx, a) == tc_warp_coll_count(ctx, b),
    decreases b,
{
    if a < b {
        lemma_tc_ring_scope(ctx, (b - 1) as nat);
        lemma_count_suffix(ctx, a, (b - 1) as nat);
        reveal(tc_warp_coll_count);
    }
}

proof fn lemma_mask_count(ctx: TcCtaCtx, a: nat, b: nat, i: nat)
    requires
        ctx.wf(),
        ctx.plan.pcs.scale_pc <= a <= b <= ctx.plan.pcs.stage2_pc,
        tc_warp_phase(ctx.plan.pcs, i, a) == tc_warp_phase(ctx.plan.pcs, i, b),
    ensures
        tc_warp_coll_count(ctx, a) == tc_warp_coll_count(ctx, b),
    decreases b,
{
    if a < b {
        lemma_rescaling_plan(ctx);
        lemma_ring_layout(ctx);
        let j = (b - 1) as nat;
        lemma_rescaling_line_scope(ctx, j);
        assert(!rescaling_pc_is_warp(ctx.plan.pcs, j));
        lemma_mask_count(ctx, a, j, i);
        reveal(tc_warp_coll_count);
    }
}

/// Only the latch changes iteration. Conditional jumps stay within a
/// collective-free interval or take the final header exit.
pub open spec fn tc_epoch_move(ctx: TcCtaCtx, i: nat, a: nat, j: nat, b: nat, warp: bool) -> bool {
    let p = ctx.plan.pcs;
    if warp {
        i == j && p.stage1_pc <= a < p.advance_pc && b == a + 1 && line_in_scope(
            ctx.lines()[a as int],
            CollectiveScope::Warp,
        )
    } else {
        ||| i == j && a == b
        ||| i == j && a < p.loop_hdr_pc && b <= p.loop_hdr_pc && i == 0
        ||| i == j && p.loop_hdr_pc <= a < p.stage1_pc && p.loop_hdr_pc <= b <= p.stage1_pc
        ||| i == j && a == p.loop_hdr_pc + 2 && b == p.loop_exit_pc && i == ctx.num_iters()
        ||| j == i + 1 && a == p.loop_latch_pc + 1 && b == p.loop_hdr_pc
        ||| i == j && p.scale_pc <= a < b <= p.stage2_pc && tc_warp_phase(p, i, a) == tc_warp_phase(
            p,
            i,
            b,
        )
        ||| i == j && p.stage1_pc <= a < p.loop_latch_pc + 1 && b == a + 1 && !line_in_scope(
            ctx.lines()[a as int],
            CollectiveScope::Warp,
        )
        ||| i == j && p.loop_exit_pc <= a && b == a + 1 && !line_in_scope(
            ctx.lines()[a as int],
            CollectiveScope::Warp,
        )
    }
}

proof fn lemma_epoch_move(ctx: TcCtaCtx, i: nat, a: nat, j: nat, b: nat, warp: bool)
    requires
        ctx.wf(),
        tc_epoch_move(ctx, i, a, j, b, warp),
    ensures
        tc_thread_warp_epoch(ctx, j, b) == tc_thread_warp_epoch(ctx, i, a) + if warp {
            1nat
        } else {
            0nat
        },
{
    lemma_ring_layout(ctx);
    let p = ctx.plan.pcs;
    if a == b {
        return;
    }
    if a < p.stage1_pc {
        lemma_count_prefix(ctx, a);
        if b <= p.stage1_pc {
            lemma_count_prefix(ctx, b);
        }
    } else if a == p.loop_latch_pc + 1 {
        lemma_count_suffix(ctx, a, p.loop_exit_pc as nat);
        lemma_count_prefix(ctx, b);
        let n = tc_warp_coll_count(ctx, p.loop_exit_pc as nat);
        assert((i + 1) * n == i * n + n) by (nonlinear_arith);
    } else if !warp && p.scale_pc <= a < b <= p.stage2_pc && tc_warp_phase(p, i, a)
        == tc_warp_phase(p, i, b) {
        lemma_mask_count(ctx, a, b, i);
    } else {
        assert(b == a + 1);
        reveal(tc_warp_coll_count);
    }
}

pub proof fn lemma_epoch_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    warp: int,
)
    requires
        ctx.wf(),
        tc_warp_epoch_ok(ctx, pre, g),
        forall|u: int|
            0 <= u < ctx.n_threads() ==> tc_epoch_move(
                ctx,
                g.th[u].iter,
                pre.threads[u].pc,
                h.th[u].iter,
                (#[trigger] post.threads[u]).pc,
                u / 32 == warp,
            ),
    ensures
        tc_warp_epoch_ok(ctx, post, h),
{
    reveal(tc_warp_epoch_ok);
    assert forall|w: int, l: int|
        0 <= w < ctx.n_threads() / 32 && 0 <= l < 32 implies tc_thread_warp_epoch(
        ctx,
        h.th[32 * w + l].iter,
        (#[trigger] post.threads[32 * w + l]).pc,
    ) == tc_thread_warp_epoch(ctx, h.th[32 * w].iter, post.threads[32 * w].pc) by {
        let t = 32 * w + l;
        let b = 32 * w;
        lemma_epoch_move(
            ctx,
            g.th[t].iter,
            pre.threads[t].pc,
            h.th[t].iter,
            post.threads[t].pc,
            w == warp,
        );
        lemma_epoch_move(
            ctx,
            g.th[b].iter,
            pre.threads[b].pc,
            h.th[b].iter,
            post.threads[b].pc,
            w == warp,
        );
    }
}

} // verus!
