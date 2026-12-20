//! Synchronous steps in the drain schedule. All participants advance together.
use super::super::consumer_frame::cons_helpers::*;
use super::super::consumer_frame::cons_wgmma_sync::*;
use super::super::consumer_frame::dispatch::*;
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::producer_frame::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::super::consumer_frame::cons_epi_frame::*;
use super::super::consumer_frame::epi_stmatrix_exists::*;
use super::super::consumer_frame::epi_stmatrix_step::*;
use super::super::consumer_frame::matrix_inputs::*;
use super::super::consumer_frame::*;
use super::convergence::*;
use super::rank::*;
use super::selection::*;
verus! {

pub proof fn lemma_bar(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (r: (
    CtaState,
    WgGhost,
))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        first(ctx, plan, pre, g, t),
        pre.threads[t].pc == plan.pcs.bar_sync_pc,
    ensures
        advances(ctx, plan, pre, g, r.0, r.1),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_producer_or_prologue_safe(ctx, plan, pre, g);
    let n = ctx.n_threads();
    let pc = pre.threads[t].pc;
    lemma_thread(ctx, plan, pre, g, t);
    assert forall|u: int| 0 <= u < n implies (#[trigger] pre.threads[u]).pc == pc by {
        lemma_thread(ctx, plan, pre, g, u);
        assert(earlier(plan, pre, g, t, u));
    }
    assert forall|u: int| 0 <= u < n implies (#[trigger] pre.threads[u]).pc == pc
        && pre.bar_epoch[u] == pre.bar_epoch[0] && pre.block_branch_history[u]
        == pre.block_branch_history[0] by {
        assert(pre.bar_epoch[u] == pre.bar_epoch[0]);
    }
    let vc = vclock_join_range(pre.vclock, 0, n as int, n);
    let acq = tma_acq_join_range(pre.tma_acquired, 0, n as int);
    let post = CtaState {
        threads: Seq::new(n, |u: int| spec_with_pc(pre.threads[u], pc + 1)),
        vclock: Seq::new(n, |u: int| vclock_tick(vc, u)),
        tma_acquired: Seq::new(n, |_: int| acq),
        bar_epoch: Seq::new(n, |u: int| pre.bar_epoch[u] + 1),
        ..pre
    };
    lemma_vclock_join_ge_wf(pre.vclock, 0, n as int, n, 0, 0);
    assert(cta_state_shapes(post, n));
    assert(step(ctx, pre, post)) by {
        reveal(cta_step);
        assert(ctx.members.len() == n);
    }
    let g2 = lemma_prologue_bar_sync_step(ctx, plan, pre, post, g, pc);
    (post, g2)
}

proof fn lemma_retire_outside(ps: Seq<PendingWgmma>, wg: int, cut: nat, ts: Seq<ThreadState>)
    ensures
        wgmma_retire_threads(ps, wg, cut, ts).len() == ts.len(),
        forall|i: int|
            0 <= i < ts.len() && !(128 * wg <= i < 128 * wg + 128)
                ==> #[trigger] wgmma_retire_threads(ps, wg, cut, ts)[i] == ts[i],
    decreases ps.len(),
{
    reveal(wgmma_retire_threads);
    if ps.len() > 0 {
        lemma_retire_outside(ps.drop_last(), wg, cut, ts);
    }
}

pub open spec fn group_update(
    ctx: WgCtx,
    pre: CtaState,
    post: CtaState,
    lo: int,
    hi: int,
    pc: nat,
) -> bool {
    &&& post.barriers == pre.barriers
    &&& (forall|u: int|
        0 <= u < ctx.n_threads() && lo <= u < hi ==> (#[trigger] pre.threads[u]).pc == pc)
    &&& (forall|u: int|
        0 <= u < ctx.n_threads() && lo <= u < hi ==> (#[trigger] post.threads[u]).pc == pc + 1)
    &&& (forall|u: int|
        0 <= u < ctx.n_threads() && !(lo <= u < hi) ==> #[trigger] post.threads[u]
            == pre.threads[u])
}

proof fn lemma_wg_frame(ctx: WgCtx, pre: CtaState, post: CtaState, wg: int, pc: nat)
    requires
        pre.threads.len() == ctx.n_threads(),
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, pc),
        forall|i: int| 0 <= i < 128 ==> (#[trigger] pre.threads[128 * wg + i]).pc == pc,
    ensures
        group_update(ctx, pre, post, 128 * wg, 128 * wg + 128, pc),
{
    reveal(cta_step_warpgroup);
    if let FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending } } =
        ctx.lines()[pc as int] {
        let cut = if pre.next_wgmma_group[wg] > max_pending {
            (pre.next_wgmma_group[wg] - max_pending) as nat
        } else {
            0nat
        };
        lemma_retire_outside(pre.pending_wgmmas, wg, cut, pre.threads);
    }
    assert(post.barriers == pre.barriers);
    assert forall|u: int| 128 * wg <= u < 128 * wg + 128 implies (#[trigger] pre.threads[u]).pc
        == pc by {
        assert(pre.threads[128 * wg + (u - 128 * wg)].pc == pc);
    }
    assert forall|u: int| #![trigger post.threads[u]] 0 <= u < ctx.n_threads() implies {
        let th = post.threads[u];
        if 128 * wg <= u < 128 * wg + 128 {
            pre.threads[u].pc == pc && th.pc == pc + 1
        } else {
            th == pre.threads[u]
        }
    } by {
        if 128 * wg <= u < 128 * wg + 128 {
            assert(pre.threads[128 * wg + (u - 128 * wg)].pc == pc);
        }
    }
}

proof fn lemma_group_rank(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
    lo: int,
    hi: int,
    pc: nat,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        wg_cta_inv(ctx, plan, post, g2),
        g.bar_done,
        0 <= lo < hi <= ctx.n_threads(),
        group_update(ctx, pre, post, lo, hi, pc),
        pc != plan.pcs.cons_arr_empty_pc,
        pc != plan.pcs.prod_tx_pc,
        pc != plan.pcs.prod_wait_pc,
        pc != plan.pcs.cons_wait_pc,
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { wait_pc, .. } ==> pc != wait_pc,
    ensures
        less(rank(ctx, plan, post, g2), rank(ctx, plan, pre, g)),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    lemma_thread(ctx, plan, pre, g, lo);
    lemma_thread(ctx, plan, post, g2, lo);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] thread_rank(
        ctx,
        plan,
        post,
        u,
    ) <= thread_rank(ctx, plan, pre, u) && (u == lo ==> thread_rank(ctx, plan, post, u)
        < thread_rank(ctx, plan, pre, u)) by {
        let th = post.threads[u];
        if lo <= u < hi {
            assert(th.pc == pc + 1);
            assert(!retry(ctx, plan, th));
        } else {
            assert(th == pre.threads[u]);
        }
    }
    lemma_pc_sum(ctx, plan, pre, post, ctx.n_threads(), lo);
    assert(credit(ctx, plan, post) == credit(ctx, plan, pre)) by {
        lemma_same_bars(ctx, plan, pre, post, plan.layout.stages as nat);
    }
}

proof fn lemma_same_bars(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState, n: nat)
    requires
        post.barriers == pre.barriers,
    ensures
        bar_rank(ctx, plan, post, n) == bar_rank(ctx, plan, pre, n),
    decreases n,
{
    if n > 0 {
        lemma_same_bars(ctx, plan, pre, post, (n - 1) as nat);
    }
}

pub proof fn lemma_group(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (r: (
    CtaState,
    WgGhost,
))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        first(ctx, plan, pre, g, t),
        g.bar_done,
        line_in_scope(ctx.lines()[pre.threads[t].pc as int], CollectiveScope::Warpgroup),
        t < 128 ==> pre.threads[t].pc == plan.pcs.prod_dec_pc,
    ensures
        advances(ctx, plan, pre, g, r.0, r.1),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    lemma_collect(ctx, plan, pre, g, t);
    let pc = pre.threads[t].pc;
    let wg = t / 128;
    let post = choose|post: CtaState| #[trigger]
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, pc);
    let g2 = if wg == 0 {
        lemma_producer_wg_step(ctx, plan, pre, post, g, pc)
    } else {
        lemma_consumer_pc(ctx, plan, pre, g, t);
        if issue_pc(plan, pc) {
            let j = choose|j: int|
                0 <= j < plan.pcs.cons_wgmma_pcs@.len() && (#[trigger] plan.pcs.cons_wgmma_pcs@[j])
                    == pc;
            assert(plan.pcs.cons_wgmma_fence_pc < plan.pcs.cons_wgmma_pcs@[j]
                < plan.pcs.cons_commit_pc);
        }
        lemma_consumer_wg_step(ctx, plan, pre, post, g, wg)
    };
    assert(step(ctx, pre, post)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(cta_step);
    }
    lemma_thread(ctx, plan, pre, g, t);
    lemma_wg_frame(ctx, pre, post, wg, pc);
    lemma_group_rank(ctx, plan, pre, post, g, g2, 128 * wg, 128 * wg + 128, pc);
    (post, g2)
}

pub proof fn lemma_matrix(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (r: (
    CtaState,
    WgGhost,
))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        first(ctx, plan, pre, g, t),
        g.bar_done,
        t >= 128,
        matrix_pc(plan, pre.threads[t].pc),
    ensures
        advances(ctx, plan, pre, g, r.0, r.1),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
    let w = t / 32;
    let pc = pre.threads[t].pc;
    let ch = choose|ch: int| 0 <= ch < sites.len() && (#[trigger] sites[ch]).pc == pc;
    lemma_matrix_convergence(ctx, plan, pre, g, t, ch);
    assert forall|i: int| 0 <= i < 32 implies (#[trigger] pre.threads[128 + 32 * (w - 4) + i]).pc
        == sites[ch].pc by {
        assert(pre.threads[32 * w + i].pc == pc);
    }
    let sc = lemma_cons_epi_stmatrix_pre(ctx, plan, pre, g, w - 4, ch);
    let sm = sites[ch];
    let post = lemma_epi_stmatrix_exists(sc, pre, sm.addr_r, sm.vals);
    assert(4 + 4 * sc.cwg + sc.warp == w);
    lemma_epi_stmatrix_unpack(sc, pre, post, sm.addr_r, sm.vals);
    let g2 = lemma_consumer_warp_frame(ctx, plan, pre, post, g, w);
    assert(cta_step_warp(
        &ctx.l,
        ctx.svc,
        ctx.c,
        ctx.place(),
        ctx.lines(),
        ctx.members,
        pre,
        post,
        w,
        pc,
    ));
    assert(step(ctx, pre, post)) by {
        reveal(cta_step);
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    }
    assert(post.barriers == pre.barriers);
    assert forall|u: int| 32 * w <= u < 32 * w + 32 implies (#[trigger] pre.threads[u]).pc
        == pc by {
        assert(pre.threads[32 * w + (u - 32 * w)].pc == pc);
    }
    assert forall|u: int| #![trigger post.threads[u]] 0 <= u < ctx.n_threads() implies {
        let th = post.threads[u];
        if 32 * w <= u < 32 * w + 32 {
            pre.threads[u].pc == pc && th.pc == pc + 1
        } else {
            th == pre.threads[u]
        }
    } by {
        if 32 * w <= u < 32 * w + 32 {
            assert(pre.threads[32 * w + (u - 32 * w)].pc == pc);
        }
    }
    lemma_group_rank(ctx, plan, pre, post, g, g2, 32 * w, 32 * w + 32, pc);
    (post, g2)
}

} // verus!
