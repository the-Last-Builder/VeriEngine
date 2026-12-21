//! Shared CTA invariant and the initial witness.
use super::cta_ctx::*;
use super::cta_drain_epoch::*;
use super::cta_epi_inv::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma::*;
use super::cta_prologue_init::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_inv::*;
use super::cta_ring_inv::*;
use super::cta_wgmma::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Before shared storage is reused, only a transpose writer can owe a proxy fence.
pub open spec fn tc_unpub_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    !(g.q_phase is ReusedForO) ==> forall|a: int| #[trigger]
        st.smem_unpublished_generic.dom().contains(a) ==> {
            let o = st.smem_unpublished_generic[a] as int;
            &&& ctx.geo().backend == TcBackend::Wgmma
            &&& 0 <= o < ctx.n_threads()
            &&& ctx.plan.lp.vt_start_pc <= st.threads[o].pc <= ctx.plan.lp.vt_fence_pc as nat
        }
}

/// A completed barrier starts its next generation immediately. A successful
/// wait cannot advance a consumer beyond the current generation.
pub open spec fn tc_phase_ok(st: CtaState) -> bool {
    &&& (forall|a: int| #[trigger] st.barriers.dom().contains(a) ==> phase::valid(st.barriers[a]))
    &&& (forall|t: int, a: int|
        0 <= t < st.threads.len() && #[trigger] st.consumer_cursor[t].dom().contains(a)
            ==> st.barriers.dom().contains(a) && st.consumer_cursor[t][a]
            <= st.barriers[a].generation)
    &&& (forall|t: int|
        0 <= t < st.threads.len() ==> (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0])
}

/// The leader can owe a transaction arrival only during its current prefetch.
#[verifier::opaque]
pub open spec fn tc_open_issue(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let pc = st.threads[0].pc;
    let n = ctx.geo().stages as nat;
    pc >= ctx.plan.pcs.loop_hdr_pc ==> forall|s: nat|
        s < n && (#[trigger] g.slots[s as int]) is Filling
            && !g.slots[s as int]->Filling_expect_done ==> {
            &&& ctx.plan.pcs.loop_body_pc + 12 < pc < ctx.plan.lp.pref_inner_end
            &&& g.slots[s as int]->Filling_iter == g.th[0].iter + n - 1
        }
}

pub open spec fn tc_cluster_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    &&& ctx.wf()
    &&& tc_cta_inv(ctx, st, g)
    &&& tc_warp_epoch_ok(ctx, st, g)
    &&& tc_open_issue(ctx, st, g)
    &&& tc_prologue_scratch_inv(ctx, st, g)
    &&& tc_ring_local_inv(ctx, st, g)
    &&& tc_rescaling_local_inv(ctx, st, g)
    &&& tc_epi_local_inv(ctx, st, g)
    &&& (ctx.geo().backend == TcBackend::Wgmma ==> tc_wgmma_local_inv(ctx, st, g))
    &&& (ctx.geo().backend == TcBackend::MmaSync ==> tc_mma_local_inv(ctx, st, g))
}

pub open spec fn tc_full_cta_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    &&& tc_cluster_inv(ctx, st, g)
    &&& (ctx.geo().backend == TcBackend::Wgmma ==> hopper_phase_clocks(st, ctx.n_threads()))
    &&& tc_unpub_ok(ctx, st, g)
    &&& tc_phase_ok(st)
}

pub proof fn lemma_tc_full_init(ctx: TcCtaCtx) -> (g: TcCtaGhost)
    requires
        ctx.wf(),
    ensures
        tc_full_cta_inv(ctx, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g),
{
    lemma_prologue_geo_facts(ctx);
    let g = lemma_tc_initial_inv(ctx);
    let n = ctx.n_threads();
    let st = cta_initial(&ctx.p, ctx.mem, n);
    assert forall|t: int| 0 <= t < n implies {
        &&& (#[trigger] g.th[t]).iter == 0
        &&& g.th[t].slot_laps.len() == ctx.geo().stages as nat
        &&& forall|s: nat| s < ctx.geo().stages ==> g.th[t].slot_laps[s as int] == 0
    } by {}
    assert forall|s: nat| s < ctx.geo().stages implies (
    #[trigger] g.slots[s as int]) is Uninit by {}
    lemma_prologue_scratch_init(ctx, g);
    lemma_ring_local_init(ctx, g);
    lemma_rescaling_local_init(ctx, g);
    lemma_epi_local_init(ctx, g);
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_wgmma_local_init(ctx, g);
    } else {
        lemma_mma_local_init(ctx, g);
    }
    assert(tc_phase_ok(st));
    reveal(tc_warp_epoch_ok);
    reveal(tc_open_issue);
    lemma_prologue_pc_order(ctx);
    assert(tc_warp_epoch_ok(ctx, st, g));
    g
}

} // verus!
