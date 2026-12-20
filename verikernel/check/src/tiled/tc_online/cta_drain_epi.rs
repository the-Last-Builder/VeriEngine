//! Finite output drain once every thread has exited the loop.
use super::cta_ctx::*;
use super::cta_drain_entry::*;
use super::cta_drain_inv::*;
use super::cta_drain_phase::*;
use super::cta_epi::*;
use super::cta_epi_bar::*;
use super::cta_epi_inv::*;
use super::cta_epi_norm::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// After loop exit only the shared and output invariants are needed.
pub open spec fn tc_output_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    &&& ctx.wf()
    &&& tc_cta_inv(ctx, st, g)
    &&& tc_epi_local_inv(ctx, st, g)
    &&& epi_active(ctx, st)
    &&& (g.q_phase is ReusedForO || epi_entry(ctx, st, g))
}

pub proof fn lemma_tc_output_intro(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, st, g),
        epi_active(ctx, st),
    ensures
        tc_output_inv(ctx, st, g),
{
    if !(g.q_phase is ReusedForO) {
        lemma_tc_input_drained(ctx, st, g);
    }
}

proof fn lemma_tc_output_terminal(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        tc_output_inv(ctx, st, g),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] st.threads[t]).pc == ctx.plan.pcs.ret_pc,
    ensures
        cta_terminal(ctx.lines(), st),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_line_scope(ctx, ctx.plan.pcs.ret_pc as nat);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
    assert(tc_th_epi_ok(ctx, st, g, 0));
    assert(g.q_phase is ReusedForO);
    assert(epi_drained(ctx, st, g));
    assert(st.pending_stores.len() == 0) by {
        reveal(tc_inv_pending);
        if st.pending_stores.len() > 0 {
            let ps = st.pending_stores[0];
            assert(tc_pending_store_ok(ctx, g, ps));
            let d = ctx.geo().d_halves as int;
            assert forall|w: int, h: int|
                0 <= w < ctx.geo().n_wgs && 0 <= h < d implies #[trigger] g.epi.store_retired[w * d
                + h] by {
                if d == 1 {
                } else {
                }
            }
        }
    }
    assert forall|a: int| #[trigger] st.barriers.dom().contains(a) implies st.barriers[a].debt == 0
        && st.barriers[a].pending == st.barriers[a].expected by {
        reveal(tc_inv_barriers);
        if a != ctx.q_bar_addr() {
            let s = choose|s: nat|
                s < ctx.geo().stages && (a == ctx.full_bar_addr(s) || a == ctx.empty_bar_addr(s));
            assert(g.slots[s as int] is Empty);
            assert(tc_bar_slot_ok(ctx, st, g, s));
        }
    }
}

/// Each lane has only forward branches in the output segment.
pub open spec fn tc_output_remaining(st: CtaState, end: nat, n: nat) -> nat
    decreases n,
{
    if n == 0 {
        0
    } else {
        tc_output_remaining(st, end, (n - 1) as nat) + (end - st.threads[n - 1].pc) as nat
    }
}

proof fn lemma_output_remaining_decreases(pre: CtaState, post: CtaState, end: nat, n: nat)
    requires
        forall|t: int| 0 <= t < n ==> pre.threads[t].pc <= (#[trigger] post.threads[t]).pc <= end,
    ensures
        tc_output_remaining(post, end, n) <= tc_output_remaining(pre, end, n),
        (exists|t: int| 0 <= t < n && pre.threads[t].pc < (#[trigger] post.threads[t]).pc)
            ==> tc_output_remaining(post, end, n) < tc_output_remaining(pre, end, n),
    decreases n,
{
    if n > 0 {
        lemma_output_remaining_decreases(pre, post, end, (n - 1) as nat);
        if exists|t: int| 0 <= t < n && pre.threads[t].pc < (#[trigger] post.threads[t]).pc {
            let t = choose|t: int|
                0 <= t < n && pre.threads[t].pc < (#[trigger] post.threads[t]).pc;
            if t < n - 1 {
                assert(tc_output_remaining(post, end, (n - 1) as nat) < tc_output_remaining(
                    pre,
                    end,
                    (n - 1) as nat,
                ));
            }
        }
    }
}

pub open spec fn tc_read_debt(st: CtaState) -> nat {
    if st.pending_stores.len() > 0 && !st.pending_stores[0].smem_read_done {
        1
    } else {
        0
    }
}

pub proof fn lemma_tc_output_progress(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        tc_output_inv(ctx, pre, g),
        !cta_terminal(ctx.lines(), pre),
    ensures
        ({
            let (post, g2) = out;
            let end = ctx.plan.pcs.ret_pc as nat;
            let n = ctx.n_threads();
            &&& tc_step(ctx, pre, post)
            &&& tc_output_inv(ctx, post, g2)
            &&& tc_output_remaining(post, end, n) <= tc_output_remaining(pre, end, n)
            &&& (tc_output_remaining(post, end, n) < tc_output_remaining(pre, end, n)
                || post.pending_stores.len() < pre.pending_stores.len() || (
            post.pending_stores.len() == pre.pending_stores.len() && tc_read_debt(post)
                < tc_read_debt(pre)))
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_live(ctx);
    reveal(tc_inv_shapes);
    let end = ctx.plan.pcs.ret_pc as nat;
    let bar = ctx.plan.pcs.epi_bar0_pc as nat;
    let n = ctx.n_threads();
    if !(exists|t: int| 0 <= t < n && (#[trigger] pre.threads[t]).pc < end) {
        assert forall|t: int| 0 <= t < n implies (#[trigger] pre.threads[t]).pc == end by {}
        lemma_tc_output_terminal(ctx, pre, g);
    }
    let (post, g2) = if exists|t: int| 0 <= t < n && (#[trigger] pre.threads[t]).pc < bar {
        let t = choose|t: int| 0 <= t < n && (#[trigger] pre.threads[t]).pc < bar;
        assert(!(g.q_phase is ReusedForO)) by {
            reveal(tc_epi_local_inv);
        }
        let (next, h) = lemma_epi_norm_next(ctx, pre, g, t);
        assert(tc_step(ctx, pre, next)) by {
            reveal(cta_step);
        }
        assert(epi_active(ctx, next));
        assert(epi_entry(ctx, next, h));
        assert forall|u: int| 0 <= u < n implies (#[trigger] next.threads[u]).pc
            >= pre.threads[u].pc by {}
        assert(exists|u: int| 0 <= u < n && (#[trigger] next.threads[u]).pc > pre.threads[u].pc);
        (next, h)
    } else {
        reveal(tc_epi_local_inv);
        if !(g.q_phase is ReusedForO) {
            assert forall|t: int| 0 <= t < n implies (#[trigger] pre.threads[t]).pc == bar by {
                reveal(tc_inv_threads);
                assert(tc_th_epi_ok(ctx, pre, g, t));
            }
        }
        let (next, h) = lemma_epi_canonical_step(ctx, pre, g);
        if !(h.q_phase is ReusedForO) {
            assert(!(g.q_phase is ReusedForO));
            lemma_epi_before_store(ctx, pre, g);
            let u = choose|u: int|
                0 <= u < n && (#[trigger] next.threads[u]).pc > pre.threads[u].pc;
            reveal(tc_inv_threads);
            assert(tc_th_epi_ok(ctx, next, h, u));
        }
        (next, h)
    };
    assert forall|u: int| 0 <= u < n implies pre.threads[u].pc <= (#[trigger] post.threads[u]).pc
        <= end by {}
    lemma_output_remaining_decreases(pre, post, end, n);
    (post, g2)
}

pub open spec fn tc_extension(ctx: TcCtaCtx, st: CtaState, ext: Seq<CtaState>) -> bool {
    cta_extension(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.svc,
        ctx.c,
        ctx.place(),
        ctx.lines(),
        ctx.members(),
        st,
        ext,
    )
}

pub proof fn lemma_tc_prepend(ctx: TcCtaCtx, pre: CtaState, post: CtaState, tail: Seq<CtaState>)
    requires
        tc_step(ctx, pre, post),
        tc_extension(ctx, post, tail),
    ensures
        tc_extension(ctx, pre, seq![pre] + tail),
{
    let ext = seq![pre] + tail;
    assert(ext.last() == tail.last());
    assert forall|i: int| 0 <= i && i + 1 < ext.len() implies tc_step(
        ctx,
        #[trigger] ext[i],
        ext[i + 1],
    ) by {
        assert(ext[i + 1] == tail[i]);
        if i > 0 {
            assert(ext[i] == tail[i - 1]);
        }
    }
}

pub proof fn lemma_tc_output_drain(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> (ext: Seq<
    CtaState,
>)
    requires
        tc_output_inv(ctx, st, g),
    ensures
        tc_extension(ctx, st, ext),
    decreases
            tc_output_remaining(st, ctx.plan.pcs.ret_pc as nat, ctx.n_threads()),
            st.pending_stores.len(),
            tc_read_debt(st),
{
    if cta_terminal(ctx.lines(), st) {
        seq![st]
    } else {
        let (post, g2) = lemma_tc_output_progress(ctx, st, g);
        let tail = lemma_tc_output_drain(ctx, post, g2);
        lemma_tc_prepend(ctx, st, post, tail);
        seq![st] + tail
    }
}

} // verus!
