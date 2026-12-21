//! Operational facts independent of the arithmetic and the chosen schedule.
use super::cta_ctx::*;
use super::cta_drain_inv::*;
use super::cta_exec_ctrl::*;
use super::cta_sym_aux::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState) -> bool {
    cta_step(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.svc,
        ctx.c,
        ctx.place(),
        ctx.lines(),
        ctx.members(),
        pre,
        post,
    )
}

proof fn lemma_phase_single(env: CtaStepEnv, pre: CtaState, post: CtaState, t: int)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        cta_state_shapes(post, env.contexts.len()),
        0 <= t < env.contexts.len(),
        tc_phase_ok(pre),
        env.step_single(pre, post, t),
    ensures
        tc_phase_ok(post),
{
    reveal(cta_step_single_thread);
    assert forall|a: int| #[trigger] post.barriers.dom().contains(a) implies {
        &&& phase::valid(post.barriers[a])
        &&& (pre.barriers.dom().contains(a) ==> pre.barriers[a].generation
            <= post.barriers[a].generation)
    } by {
        if pre.barriers.dom().contains(a) {
            assert(phase::valid(pre.barriers[a]));
            assert(spans_overlap(a, 8, a, 8));
        }
    }
    assert forall|u: int, a: int|
        0 <= u < post.threads.len() && #[trigger] post.consumer_cursor[u].dom().contains(
            a,
        ) implies post.barriers.dom().contains(a) && post.consumer_cursor[u][a]
        <= post.barriers[a].generation by {
        if pre.consumer_cursor[u].dom().contains(a) {
            assert(pre.barriers.dom().contains(a));
        }
        if u == t && post.consumer_cursor[u].get(a) != pre.consumer_cursor[u].get(a) {
            let b = pre.barriers[a];
            let k = if pre.consumer_cursor[t].dom().contains(a) {
                pre.consumer_cursor[t][a]
            } else {
                0nat
            };
            assert(phase::waiting_for(b, k, (k % 2) as int) && phase::parity_passes(
                b,
                (k % 2) as int,
            ));
            assert(k < b.generation);
        }
    }
}

proof fn lemma_phase_service(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    svc: (int, u32),
    reads: Seq<MemoryEvent>,
)
    requires
        tc_phase_ok(pre),
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            svc.0,
            svc.1,
            reads,
        ),
    ensures
        tc_phase_ok(post),
{
    reveal(cta_step_tma_service);
    let mb = pre.pending_loads[svc.0].mbar_addr;
    assert(phase::valid(post.barriers[mb]));
    assert forall|u: int, a: int|
        0 <= u < post.threads.len() && #[trigger] post.consumer_cursor[u].dom().contains(
            a,
        ) implies post.barriers.dom().contains(a) && post.consumer_cursor[u][a]
        <= post.barriers[a].generation by {
        assert(pre.consumer_cursor[u].dom().contains(a));
    }
}

/// Barrier epochs advance together, and only a wait advances a cursor.
pub proof fn lemma_tc_phase_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState)
    requires
        tc_phase_ok(pre),
        tc_step(ctx, pre, post),
    ensures
        tc_phase_ok(post),
{
    reveal(cta_step);
    let n = ctx.members().len();
    assert forall|t: int|
        0 <= t < n && #[trigger] cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
            t,
        ) implies tc_phase_ok(post) by {
        lemma_phase_single(tc_step_env(ctx), pre, post, t);
    }
    assert forall|i: int, chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            i,
            chunk,
            reads,
        ) implies tc_phase_ok(post) by {
        lemma_phase_service(ctx, pre, post, (i, chunk), reads);
    }
    assert forall|i: int, b: Seq<Seq<int>>, v: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, i, b, v) implies tc_phase_ok(post) by {
        reveal(cta_step_tma_store_read);
    }
    assert forall|i: int, w: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            i,
            w,
        ) implies tc_phase_ok(post) by {
        reveal(cta_step_tma_retire);
    }
    assert forall|gw: int, pc: nat| #[trigger]
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
            gw,
            pc,
        ) implies tc_phase_ok(post) by {
        reveal(cta_step_warp);
    }
    assert forall|wg: int, pc: nat| #[trigger]
        cta_step_warpgroup(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            pre,
            post,
            wg,
            pc,
        ) implies tc_phase_ok(post) by {
        reveal(cta_step_warpgroup);
    }
    if post.bar_epoch == Seq::new(n, |t: int| pre.bar_epoch[t] + 1) {
        assert forall|t: int| 0 <= t < n implies (#[trigger] post.bar_epoch[t])
            == post.bar_epoch[0] by {
            assert(pre.bar_epoch[t] == pre.bar_epoch[0]);
        }
    }
}

} // verus!
