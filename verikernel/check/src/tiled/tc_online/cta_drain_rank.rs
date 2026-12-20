//! Lexicographic progress for a finite interleaving of the input and compute stages.
use super::cta_ctx::*;
use super::cta_drain_entry::*;
use super::cta_drain_inv::*;
use super::cta_epi::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_wgmma::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// A prefix may stop between an unsuccessful poll and its backward branch.
/// The branch returns to a label two instructions earlier.
pub open spec fn tc_retry(ctx: TcCtaCtx, th: ThreadState) -> bool {
    let p = ctx.plan.pcs;
    (th.pc == ctx.pm.q_wait_pc + 2 && spec_current_p(th, ctx.pm.top_p) == Ok(false)) || ((th.pc
        == p.loop_body_pc + 8 || th.pc == p.wait_full_pc + 5) && spec_current_p(
        th,
        ctx.plan.lp.loop_p,
    ) == Ok(false))
}

pub open spec fn tc_pc_debt(ctx: TcCtaCtx, th: ThreadState) -> nat {
    (ctx.plan.pcs.ret_pc - th.pc) as nat + if tc_retry(ctx, th) {
        3nat
    } else {
        0nat
    }
}

pub open spec fn tc_lane_progress(ctx: TcCtaCtx, before: ThreadState, after: ThreadState) -> bool {
    !tc_retry(ctx, after) && (before.pc < after.pc || (tc_retry(ctx, before) && after.pc + 2
        == before.pc))
}

pub open spec fn tc_loop_remaining(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, n: nat) -> (nat, nat)
    decreases n,
{
    if n == 0 {
        (0, 0)
    } else {
        let (iters, pcs) = tc_loop_remaining(ctx, st, g, (n - 1) as nat);
        (
            iters + (ctx.num_iters() - g.th[n - 1].iter) as nat,
            pcs + tc_pc_debt(ctx, st.threads[n - 1]),
        )
    }
}

pub open spec fn tc_forward_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
) -> bool {
    &&& (forall|u: int|
        #![trigger post.threads[u]]
        #![trigger h.th[u]]
        0 <= u < ctx.n_threads() ==> g.th[u].iter < h.th[u].iter || (g.th[u].iter == h.th[u].iter
            && (tc_lane_progress(ctx, pre.threads[u], post.threads[u]) || (pre.threads[u].pc
            == post.threads[u].pc && tc_retry(ctx, pre.threads[u]) == tc_retry(
            ctx,
            post.threads[u],
        )))))
    &&& tc_some_advance(pre, post, g, h, ctx.n_threads())
}

pub open spec fn tc_some_advance(
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    n: nat,
) -> bool {
    exists|u: int|
        #![trigger g.th[u]]
        #![trigger post.threads[u]]
        0 <= u < n && (g.th[u].iter < h.th[u].iter || pre.threads[u].pc != post.threads[u].pc)
}

proof fn lemma_rank_sum(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    n: nat,
)
    requires
        n <= ctx.n_threads(),
        tc_forward_step(ctx, pre, post, g, h),
        forall|u: int|
            0 <= u < n ==> (#[trigger] post.threads[u]).pc <= ctx.plan.pcs.ret_pc && h.th[u].iter
                <= ctx.num_iters(),
    ensures
        ({
            let x = tc_loop_remaining(ctx, pre, g, n);
            let y = tc_loop_remaining(ctx, post, h, n);
            &&& y.0 <= x.0
            &&& (y.0 == x.0 ==> y.1 <= x.1)
            &&& (tc_some_advance(pre, post, g, h, n) ==> y.0 < x.0 || y.1 < x.1)
        }),
    decreases n,
{
    if n > 0 {
        lemma_rank_sum(ctx, pre, post, g, h, (n - 1) as nat);
        let t = n - 1;
        let a = pre.threads[t];
        let b = post.threads[t];
        assert(b.pc <= ctx.plan.pcs.ret_pc);
        assert(g.th[t].iter <= h.th[t].iter <= ctx.num_iters());
        if g.th[t].iter == h.th[t].iter {
            assert(tc_pc_debt(ctx, b) <= tc_pc_debt(ctx, a));
            if a.pc != b.pc {
                assert(tc_pc_debt(ctx, b) < tc_pc_debt(ctx, a));
            } else if tc_some_advance(pre, post, g, h, n) {
                let u = choose|u: int|
                    #![trigger g.th[u]]
                    #![trigger post.threads[u]]
                    0 <= u < n && (g.th[u].iter < h.th[u].iter || pre.threads[u].pc
                        != post.threads[u].pc);
                assert(0 <= u < n);
                assert(g.th[u].iter < h.th[u].iter || pre.threads[u].pc != post.threads[u].pc);
                if u == t {
                    assert(false);
                }
                assert(u < t);
                assert(tc_some_advance(pre, post, g, h, t as nat));
            }
        }
    }
}

pub proof fn lemma_tc_forward_rank(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_forward_step(ctx, pre, post, g, h),
        tc_cta_inv(ctx, post, h),
    ensures
        ({
            let x = tc_loop_remaining(ctx, pre, g, ctx.n_threads());
            let y = tc_loop_remaining(ctx, post, h, ctx.n_threads());
            y.0 < x.0 || (y.0 == x.0 && y.1 < x.1)
        }),
{
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    lemma_rank_sum(ctx, pre, post, g, h, ctx.n_threads());
}

/// The loop counter can be recovered from the instruction pointer and the
/// induction register. Service steps need no equality of whole ghost records.
pub proof fn lemma_tc_iter_unique(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        tc_inv_threads(ctx, post, h),
        0 <= t < ctx.n_threads(),
        pre.threads[t] == post.threads[t],
    ensures
        g.th[t].iter == h.th[t].iter,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    reveal(tc_inv_threads);
    let pc = pre.threads[t].pc;
    assert(post.threads[t].pc == pc);
    let p = ctx.plan.pcs;
    if p.loop_hdr_pc <= pc < p.loop_exit_pc {
        assert(tc_th_persist_ok(ctx, pre, g, t));
        assert(tc_th_persist_ok(ctx, post, h, t));
        let b = ctx.geo().bc as nat;
        let j = if pc == p.loop_latch_pc + 1 {
            1nat
        } else {
            0nat
        };
        let x = g.th[t].iter + j;
        let y = h.th[t].iter + j;
        assert(spec_current_r(pre.threads[t], ctx.plan.regs.kv_j) == Ok((x * b) as int));
        assert(spec_current_r(post.threads[t], ctx.plan.regs.kv_j) == Ok((y * b) as int));
        assert(x == y) by (nonlinear_arith)
            requires
                x * b == y * b,
                b > 0,
        ;
    }
}

pub proof fn lemma_tc_service_rank(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    n: nat,
)
    requires
        ctx.wf(),
        n <= ctx.n_threads(),
        pre.threads == post.threads,
        tc_inv_threads(ctx, pre, g),
        tc_inv_threads(ctx, post, h),
    ensures
        tc_loop_remaining(ctx, pre, g, n) == tc_loop_remaining(ctx, post, h, n),
    decreases n,
{
    if n > 0 {
        lemma_tc_service_rank(ctx, pre, post, g, h, (n - 1) as nat);
        lemma_tc_iter_unique(ctx, pre, post, g, h, n - 1);
    }
}

proof fn lemma_min_prefix(st: CtaState, g: TcCtaGhost, n: nat) -> (t: int)
    requires
        0 < n <= st.threads.len(),
        n <= g.th.len(),
    ensures
        0 <= t < n,
        forall|u: int|
            #![trigger g.th[u]]
            #![trigger st.threads[u]]
            0 <= u < n ==> g.th[t].iter < g.th[u].iter || (g.th[t].iter == g.th[u].iter
                && st.threads[t].pc <= st.threads[u].pc),
    decreases n,
{
    if n == 1 {
        0
    } else {
        let t = lemma_min_prefix(st, g, (n - 1) as nat);
        let k = n - 1;
        let r = if g.th[t].iter < g.th[k].iter || (g.th[t].iter == g.th[k].iter && st.threads[t].pc
            <= st.threads[k].pc) {
            t
        } else {
            k
        };
        assert forall|u: int| 0 <= u < n implies g.th[r].iter < g.th[u].iter || (g.th[r].iter
            == g.th[u].iter && st.threads[r].pc <= (#[trigger] st.threads[u]).pc) by {
            if u < k {
                assert(g.th[t].iter < g.th[u].iter || (g.th[t].iter == g.th[u].iter
                    && st.threads[t].pc <= st.threads[u].pc));
            } else {
                assert(u == k);
            }
        }
        r
    }
}

pub proof fn lemma_tc_min_thread(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> (t: int)
    requires
        tc_full_cta_inv(ctx, st, g),
        !epi_active(ctx, st),
    ensures
        tc_is_min_thread(ctx, st, g, t),
        st.threads[t].pc < ctx.plan.pcs.loop_exit_pc,
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    let t = lemma_min_prefix(st, g, ctx.n_threads());
    assert forall|u: int| 0 <= u < ctx.n_threads() implies g.th[t].iter < g.th[u].iter || (
    g.th[t].iter == g.th[u].iter && st.threads[t].pc <= (#[trigger] st.threads[u]).pc) by {}
    if st.threads[t].pc >= ctx.plan.pcs.loop_exit_pc {
        lemma_epi_layout(ctx);
        assert(tc_th_epi_ok(ctx, st, g, t));
        assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] st.threads[u]).pc
            >= ctx.plan.pcs.loop_exit_pc by {}
        lemma_tc_epi_active(ctx, st, g);
    }
    t
}

} // verus!
