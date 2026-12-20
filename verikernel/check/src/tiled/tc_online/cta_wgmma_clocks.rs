//! Barrier clocks retain CTA width throughout a reachable execution.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_wgmma_s1_desc::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub open spec fn hopper_phase_clocks(st: CtaState, n: nat) -> bool {
    forall|key: (int, nat)| #[trigger]
        st.barrier_phase_vclock.dom().contains(key) ==> st.barrier_phase_vclock[key].len() == n
}

proof fn lemma_phase_clock_single(env: CtaStepEnv, pre: CtaState, post: CtaState, t: int)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        hopper_phase_clocks(pre, env.contexts.len()),
        env.step_single(pre, post, t),
    ensures
        hopper_phase_clocks(post, env.contexts.len()),
{
    reveal(cta_step_single_thread);
    let n = env.contexts.len();
    assert forall|key: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(key) implies post.barrier_phase_vclock[key].len()
        == n by {
        if pre.barrier_phase_vclock.dom().contains(key) {
            assert(pre.barrier_phase_vclock[key].len() == n);
        }
    }
}

pub proof fn lemma_phase_clock_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState)
    requires
        hopper_phase_clocks(pre, ctx.members().len()),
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
        ),
    ensures
        hopper_phase_clocks(post, ctx.members().len()),
{
    reveal(cta_step);
    let env = hopper_step_env(ctx);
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
        ) implies hopper_phase_clocks(post, n) by {
        lemma_phase_clock_single(env, pre, post, t);
    }
    assert forall|idx: int, chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            idx,
            chunk,
            reads,
        ) implies post.barrier_phase_vclock == pre.barrier_phase_vclock by {
        reveal(cta_step_tma_service);
    }
    assert forall|idx: int, snap_b: Seq<Seq<int>>, snap_i: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(
            &ctx.s,
            &ctx.l,
            pre,
            post,
            idx,
            snap_b,
            snap_i,
        ) implies post.barrier_phase_vclock == pre.barrier_phase_vclock by {
        reveal(cta_step_tma_store_read);
    }
    assert forall|idx: int, written: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            idx,
            written,
        ) implies post.barrier_phase_vclock == pre.barrier_phase_vclock by {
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
        ) implies post.barrier_phase_vclock == pre.barrier_phase_vclock by {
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
        ) implies post.barrier_phase_vclock == pre.barrier_phase_vclock by {
        reveal(cta_step_warpgroup);
    }
}

pub proof fn lemma_phase_clock_prefix(ctx: TcCtaCtx, states: Seq<CtaState>, k: int)
    requires
        cta_prefix(
            &ctx.s,
            &ctx.p,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.members(),
            ctx.mem,
            states,
        ),
        0 <= k < states.len(),
    ensures
        hopper_phase_clocks(states[k], ctx.members().len()),
    decreases k,
{
    reveal(cta_prefix);
    if k > 0 {
        lemma_phase_clock_prefix(ctx, states, k - 1);
        lemma_phase_clock_step(ctx, states[k - 1], states[k]);
    }
}

} // verus!
