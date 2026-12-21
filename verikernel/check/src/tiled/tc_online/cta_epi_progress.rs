//! Convergence of each collective at the earliest enabled output instruction.
use super::cta_ctx::*;
use super::cta_epi::*;
use super::cta_epi_access::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// At the final iteration a lexicographic minimum is also a minimum PC.
/// A pending operation would belong to a warpgroup whose leader has already exited.
pub proof fn lemma_epi_from_min(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        tc_is_min_thread(ctx, st, g, t),
        ctx.plan.pcs.loop_exit_pc as nat <= st.threads[t].pc,
        ctx.geo().backend == TcBackend::Wgmma ==> tc_wgmma_local_inv(ctx, st, g),
    ensures
        epi_active(ctx, st),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tc_th_loop_ok);
    hide(tc_th_persist_ok);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    assert(tc_th_epi_ok(ctx, st, g, t));
    assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] st.threads[u]).pc
        >= ctx.plan.pcs.loop_exit_pc as nat by {
        assert(st.threads[u].pc < ctx.lines().len());
        assert(g.th[u].iter <= ctx.num_iters());
    }
    let q = st.pending_wgmmas;
    if q.len() > 0 {
        reveal(tc_inv_pending);
        reveal(tc_wgmma_local_inv);
        let pw = q[q.len() - 1];
        let wg = pw.warpgroup;
        assert(tc_pending_wgmma_ok(ctx, g, pw));
        assert(tc_hopper_wg_ok(ctx, st, g, wg as int));
        assert(st.threads[128 * (wg as int)].pc >= ctx.plan.pcs.loop_exit_pc as nat);
        assert(wg_pending(q, wg).len() == 0);
        assert(q.drop_last().push(pw) =~= q);
        lemma_wg_pending_push(q.drop_last(), pw, wg);
    }
}

pub(super) proof fn lemma_epi_min(st: CtaState, n: int) -> (t: int)
    requires
        0 < n <= st.threads.len(),
    ensures
        0 <= t < n,
        forall|u: int| 0 <= u < n ==> st.threads[t].pc <= (#[trigger] st.threads[u]).pc,
    decreases n,
{
    if n == 1 {
        0
    } else {
        let u = lemma_epi_min(st, n - 1);
        if st.threads[u].pc <= st.threads[n - 1].pc {
            u
        } else {
            n - 1
        }
    }
}

proof fn lemma_epi_last_lane(ctx: TcCtaCtx, pc: nat, next: nat)
    requires
        ctx.wf(),
        epi_pc_is_warp(ctx, pc),
        pc <= next,
        epi_done(ctx, pc) == epi_done(ctx, next),
    ensures
        pc == next,
{
    lemma_epi_layout(ctx);
    let st = ctx.plan.pcs.epi_st_pc as int;
    let k = (pc as int - st) / 12;
    assert(pc == st + 12 * k + 10);
    assert(epi_done(ctx, pc) == k && k < 4 * ctx.geo().d_halves);
    if pc < next {
        assert(next < ctx.plan.pcs.epi_fence_pc as nat);
        assert((next as int - st + 1) / 12 > k);
    }
}

pub(super) proof fn lemma_epi_converged(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        tc_epi_local_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.loop_exit_pc as nat <= st.threads[t].pc,
        forall|u: int|
            0 <= u < ctx.n_threads() ==> st.threads[t].pc <= (#[trigger] st.threads[u]).pc,
    ensures
        epi_pc_is_block(ctx, st.threads[t].pc) ==> forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] st.threads[u]).pc == st.threads[t].pc,
        epi_pc_is_warp(ctx, st.threads[t].pc) ==> epi_warp_ready(ctx, st, t / 32, st.threads[t].pc),
        st.threads[t].pc == ctx.plan.epi.store_end_pc - 1 ==> t == 0 && g.epi.stores_committed,
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(epi_queue);
    hide(epi_bytes);
    hide(epi_pack);
    hide(tc_epi_norm_ok);
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
    let pc = st.threads[t].pc;
    assert(tc_th_epi_ok(ctx, st, g, t));
    if epi_pc_is_block(ctx, pc) {
        assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] st.threads[u]).pc
            == pc by {
            assert(tc_th_epi_ok(ctx, st, g, u));
        }
    }
    if epi_pc_is_warp(ctx, pc) {
        let gw = t / 32;
        assert(tc_epi_st_ok(ctx, st, g, t));
        assert forall|l: int| 0 <= l < 32 implies (#[trigger] st.threads[32 * gw + l]).pc == pc by {
            let u = 32 * gw + l;
            assert(tc_epi_st_ok(ctx, st, g, u));
            assert(ctx.t_gwarp(t) == gw && ctx.t_gwarp(u) == gw);
            assert(epi_done(ctx, st.threads[u].pc) == epi_done(ctx, pc));
            lemma_epi_last_lane(ctx, pc, st.threads[u].pc);
        }
    }
}

} // verus!
