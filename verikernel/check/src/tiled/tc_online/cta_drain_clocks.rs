//! Visibility and pending matrix operations across steps outside the matrix stages.
use super::cta_ctx::*;
use super::cta_drain_inv::*;
use super::cta_drain_step::*;
use super::cta_epi_bar::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_rescaling_clocks::*;
use super::cta_rescaling_warp::*;
use super::cta_ring_tma_layout::*;
use super::cta_sym_aux::*;
use super::cta_tma_exec::*;
use super::cta_wgmma::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub open spec fn tc_clock_frame(ctx: TcCtaCtx, pre: CtaState, post: CtaState) -> bool {
    let n = ctx.n_threads();
    &&& post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group
    &&& post.wgmma_seen_fence == pre.wgmma_seen_fence
    &&& (forall|w: int|
        0 <= w < ctx.geo().n_wgs && (forall|l: int|
            0 <= l < 128 ==> hopper_pc(ctx, (#[trigger] pre.threads[128 * w + l]).pc)) ==> {
            &&& (#[trigger] post.wgmma_unfenced_f[w]) == pre.wgmma_unfenced_f[w]
            &&& post.wgmma_unfenced_r[w] == pre.wgmma_unfenced_r[w]
        })
    &&& (forall|t: int, u: int| 0 <= t < n && 0 <= u < n ==> post.vclock[t][u] >= pre.vclock[t][u])
    &&& (forall|t: int, a: int|
        0 <= t < n && #[trigger] pre.tma_acquired[t].dom().contains(a)
            ==> post.tma_acquired[t].dom().contains(a) && post.tma_acquired[t][a]
            >= pre.tma_acquired[t][a])
    &&& (forall|a: int|
        ctx.vt_base() <= a < ctx.vt_base() + (ctx.geo().feat_dim as int) * 128 ==> {
            &&& #[trigger] post.smem.get(a) == pre.smem.get(a)
            &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
            &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
            &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
            &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
            &&& post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
        })
    &&& tc_hopper_vclock_wf(ctx, post)
}

#[verifier::rlimit(25)]
pub proof fn lemma_scalar_effect(env: CtaStepEnv, pre: CtaState, post: CtaState, t: int)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        env.step_single(pre, post, t),
    ensures
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group
            && post.wgmma_seen_fence == pre.wgmma_seen_fence,
        forall|w: int|
            0 <= w < env.contexts.len() / 128 && w != t / 128 ==> (
            #[trigger] post.wgmma_unfenced_f[w]) == pre.wgmma_unfenced_f[w]
                && post.wgmma_unfenced_r[w] == pre.wgmma_unfenced_r[w],
        forall|u: int|
            0 <= u < env.contexts.len() && u != t ==> (#[trigger] post.threads[u]) == pre.threads[u]
                && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u]
                == pre.packed_regs[u],
        forall|u: int, v: int|
            0 <= u < env.contexts.len() && 0 <= v < env.contexts.len() ==> post.vclock[u][v]
                >= pre.vclock[u][v],
        forall|u: int, a: int|
            0 <= u < env.contexts.len() && #[trigger] pre.tma_acquired[u].dom().contains(a)
                ==> post.tma_acquired[u].dom().contains(a) && post.tma_acquired[u][a]
                >= pre.tma_acquired[u][a],
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_reads
            == pre.smem_last_reads && post.smem_tma_sync == pre.smem_tma_sync,
        (post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
            == pre.smem_unpublished_generic) || (post.smem_last_write == spec_fence_next_last_write(
            pre,
            t,
            pre.vclock[t][t] + 1,
        ) && post.smem_unpublished_generic == spec_fence_next_unpub(pre, t) && post.vclock[t][t]
            == pre.vclock[t][t] + 1),
        !line_in_scope(env.lines[pre.threads[t].pc as int], CollectiveScope::Warp)
            && !line_in_scope(env.lines[pre.threads[t].pc as int], CollectiveScope::Block),
{
    reveal(cta_step_single_thread);
    assert(pre.vclock[t].len() == env.contexts.len());
}

#[verifier::rlimit(35)]
pub proof fn lemma_single_clocks(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        !hopper_pc(ctx, pre.threads[t].pc),
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_clock_frame(ctx, pre, post),
{
    lemma_prologue_geo_facts(ctx);
    lemma_hopper_pcs_order(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_wgmma_local_inv);
    reveal(tc_clock_frame);
    let n = ctx.n_threads();
    let lp = &ctx.plan.lp;
    assert(!(lp.vt_start_pc <= pre.threads[t].pc <= lp.vt_bar_post_pc));
    lemma_scalar_effect(tc_step_env(ctx), pre, post, t);
    assert forall|w: int|
        0 <= w < ctx.geo().n_wgs && (forall|l: int|
            0 <= l < 128 ==> hopper_pc(ctx, (#[trigger] pre.threads[128 * w + l]).pc)) implies {
        &&& (#[trigger] post.wgmma_unfenced_f[w]) == pre.wgmma_unfenced_f[w]
        &&& post.wgmma_unfenced_r[w] == pre.wgmma_unfenced_r[w]
    } by {
        if w == t / 128 {
            assert(pre.threads[128 * w + (t - 128 * w)] == pre.threads[t]);
        }
    }
    assert forall|u: int, v: int| 0 <= u < n && 0 <= v < n implies post.vclock[u][v]
        >= pre.vclock[u][v] by {
        assert(pre.vclock[u].len() == n);
    }
    assert forall|a: int| #[trigger] post.smem_last_write.dom().contains(a) implies {
        let (w, clk) = post.smem_last_write[a];
        (w as int) < n && clk <= post.vclock[w as int][w as int]
    } by {
        reveal(spec_fence_next_last_write);
        if pre.smem_last_write.dom().contains(a) {
            let w = pre.smem_last_write[a].0;
            assert(post.vclock[w as int][w as int] >= pre.vclock[w as int][w as int]);
        }
    }
    assert forall|a: int|
        ctx.vt_base() <= a < ctx.vt_base() + (ctx.geo().feat_dim as int) * 128 implies {
        &&& #[trigger] post.smem.get(a) == pre.smem.get(a)
        &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
        &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
        &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
        &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
        &&& post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
    } by {
        reveal(spec_fence_next_last_write);
        reveal(spec_fence_next_unpub);
        assert(!pre.smem_unpublished_generic.dom().contains(a));
    }
}

pub proof fn lemma_bar_clocks(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, pre, g),
        ctx.geo().backend == TcBackend::Wgmma,
        cta_step_block(ctx, pre, post, ctx.pm.bar0_pc as nat),
    ensures
        tc_clock_frame(ctx, pre, post),
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_wgmma_local_inv);
    reveal(tc_clock_frame);
    let n = ctx.n_threads();
    assert forall|u: int, v: int| 0 <= u < n && 0 <= v < n implies post.vclock[u][v]
        >= pre.vclock[u][v] by {
        lemma_vclock_join_ge(pre.vclock, 0, n as int, n, u);
    }
    assert forall|u: int, a: int|
        0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(
            a,
        ) implies post.tma_acquired[u].dom().contains(a) && post.tma_acquired[u][a]
        >= pre.tma_acquired[u][a] by {
        lemma_acquired_range(pre.tma_acquired, 0, n as int, u, a);
    }
}

pub proof fn lemma_service_clocks(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    i: int,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_service_step(ctx, pre, post, i),
    ensures
        tc_clock_frame(ctx, pre, post),
{
    let (chunk, reads) = choose|chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(&ctx.s, &ctx.l, &ctx.inp, ctx.members(), pre, post, i, chunk, reads);
    lemma_prologue_geo_facts(ctx);
    lemma_exec_tma_service_raw(tc_step_env(ctx), pre, post, i, chunk, reads);
    lemma_load_layout(ctx, pre, g, i);
    reveal(tc_wgmma_local_inv);
    reveal(tc_clock_frame);
}

pub proof fn lemma_reduction_clocks(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        ctx.geo().backend == TcBackend::Wgmma,
        shuffle_frame(ctx, pre, post, w),
        !hopper_pc(ctx, pre.threads[32 * w].pc),
        0 <= w && 32 * w + 32 <= ctx.n_threads(),
    ensures
        tc_clock_frame(ctx, pre, post),
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_wgmma_local_inv);
    reveal(tc_clock_frame);
    lemma_shuffle_clocks(ctx, pre, post, w);
    assert(tc_hopper_vclock_wf(ctx, pre));
    assert(tc_hopper_vclock_wf(ctx, post));
    assert forall|v: int|
        0 <= v < ctx.geo().n_wgs && (forall|l: int|
            0 <= l < 128 ==> hopper_pc(ctx, (#[trigger] pre.threads[128 * v + l]).pc)) implies {
        &&& (#[trigger] post.wgmma_unfenced_f[v]) == pre.wgmma_unfenced_f[v]
        &&& post.wgmma_unfenced_r[v] == pre.wgmma_unfenced_r[v]
    } by {
        if v == 32 * w / 128 {
            assert(0 <= 32 * w - 128 * v < 128);
            assert(pre.threads[128 * v + (32 * w - 128 * v)] == pre.threads[32 * w]);
        }
    }
}

} // verus!
