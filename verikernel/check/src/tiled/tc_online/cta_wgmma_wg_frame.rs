//! Global clock and transpose invariants across warpgroup steps.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Preserves `tc_hopper_global_ok` & `tc_hopper_vt_ok` across any Stage-1/Stage-2
/// warpgroup op that keeps `smem*`, `barriers`, `bar_epoch`, `g.vt`, `g.q_phase`, `g.slots`
/// unchanged and keeps `wg` threads outside `[vt_start_pc ..= vt_bar_post_pc]`.
pub proof fn lemma_hopper_wg_global_vt_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    wg_spc: (int, nat),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg_spc.0 < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        tc_hopper_global_ok(ctx, pre, g),
        tc_hopper_vt_ok(ctx, pre, g),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt,
        forall|t: int|
            #![trigger g2.th[t]]
            #![trigger g.th[t]]
            0 <= t < ctx.n_threads() ==> g2.th[t].iter == g.th[t].iter && g2.th[t].q_waited
                == g.th[t].q_waited,
        post.bar_epoch == pre.bar_epoch && post.barriers == pre.barriers,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        forall|t: int, u: int|
            0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u]
                >= pre.vclock[t][u],
        forall|t: int, mb: int|
            0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]).pc == (if 128 * wg_spc.0 <= t
                < 128 * wg_spc.0 + 128 {
                wg_spc.1 + 1
            } else {
                pre.threads[t].pc
            }),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg_spc.0 + lt]).pc == wg_spc.1,
        (s1_fence_pc(ctx) as nat <= wg_spc.1 && (wg_spc.1 < s1_commit_pc(ctx) as nat || (
        ctx.geo().n_wgs == 2 && wg_spc.1 == s1_commit_pc(ctx) as nat))) || (
        ctx.plan.pcs.stage2_pc as nat <= wg_spc.1 < ctx.plan.lp.wgmma_wait_s2_pc as nat),
    ensures
        tc_hopper_global_ok(ctx, post, g2),
        tc_hopper_vt_ok(ctx, post, g2),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let pcs = ctx.plan.pcs;
    assert(tc_hopper_global_ok(ctx, post, g2)) by {
        assert forall|t: int| 0 <= t < n implies ((#[trigger] post.threads[t]).pc
            < pcs.loop_exit_pc as nat) == (pre.threads[t].pc < pcs.loop_exit_pc as nat) by {
            if 128 * wg_spc.0 <= t < 128 * wg_spc.0 + 128 {
                assert(pre.threads[128 * wg_spc.0 + (t - 128 * wg_spc.0)] == pre.threads[t]);
            }
        }
        if geo.n_wgs == 1 && !(exists|t: int|
            0 <= t < n && lp.vt_start_pc as nat <= (#[trigger] post.threads[t]).pc
                <= lp.wgmma_wait_s2_pc as nat) {
            assert(!(exists|t: int|
                0 <= t < n && lp.vt_start_pc as nat <= (#[trigger] pre.threads[t]).pc
                    <= lp.wgmma_wait_s2_pc as nat)) by {
                assert forall|t: int| 0 <= t < n implies !(lp.vt_start_pc as nat <= (
                #[trigger] pre.threads[t]).pc <= lp.wgmma_wait_s2_pc as nat) by {
                    assert(post.threads[t] == post.threads[t]);
                    if 128 * wg_spc.0 <= t < 128 * wg_spc.0 + 128 {
                        assert(pre.threads[128 * wg_spc.0 + (t - 128 * wg_spc.0)]
                            == pre.threads[t]);
                    }
                }
            }
            assert forall|t: int, a: int|
                0 <= t < n && ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int)
                    * 128 implies #[trigger] smem_byte_writable(
                post.vclock[t],
                post.tma_acquired[t],
                post,
                a,
                false,
            ) by {
                assert(smem_byte_writable(pre.vclock[t], pre.tma_acquired[t], pre, a, false));
                if pre.smem_tma_sync.dom().contains(a) {
                    assert(pre.tma_acquired[t].dom().contains(pre.smem_tma_sync[a].0)
                        || !pre.tma_acquired[t].dom().contains(pre.smem_tma_sync[a].0));
                }
            }
        }
    }
    assert(tc_hopper_vt_ok(ctx, post, g2)) by {
        touch(pre.threads[0]);
        touch(post.threads[0]);
        touch(pre.threads[128 * wg_spc.0 + 0]);
        assert(!(lp.vt_start_pc as nat <= pre.threads[0].pc <= lp.vt_bar_post_pc as nat));
        assert forall|t: int| 0 <= t < n implies (lp.vt_start_pc as nat <= (
        #[trigger] post.threads[t]).pc <= lp.vt_bar_post_pc as nat) == (lp.vt_start_pc as nat
            <= pre.threads[t].pc <= lp.vt_bar_post_pc as nat) && ((lp.vt_bar_post_pc as nat)
            < post.threads[t].pc < pcs.loop_exit_pc as nat) == ((lp.vt_bar_post_pc as nat)
            < pre.threads[t].pc < pcs.loop_exit_pc as nat) && g2.th[t].iter == g.th[t].iter by {
            touch(pre.threads[t]);
            touch(g2.th[t]);
            if 128 * wg_spc.0 <= t < 128 * wg_spc.0 + 128 {
                touch(pre.threads[128 * wg_spc.0 + (t - 128 * wg_spc.0)]);
            }
        }
    }
}

/// Transfers `tc_inv_smem` across a `V_T` phase reset (`s1_commit` for `n_wgs == 1` or
/// `vt_bar_pre` for `n_wgs == 2`) given `tc_inv_smem(ctx, pre, g)` and full `V_T` writability.
pub proof fn lemma_hopper_smem_vt_reset(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_shapes(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        tc_inv_smem(ctx, pre, g),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi,
        !g2.vt.ready && g2.vt.warps_done.len() == ctx.n_threads() / 32,
        forall|gw: int| 0 <= gw < (ctx.n_threads() / 32) as int ==> g2.vt.warps_done[gw] == 0nat,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.pending_loads == pre.pending_loads
            && post.barriers == pre.barriers && post.barrier_phase_vclock
            == pre.barrier_phase_vclock,
        forall|t: int, u: int|
            0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u]
                >= pre.vclock[t][u],
        forall|t: int, mb: int|
            0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
        forall|t: int, a: int|
            0 <= t < ctx.n_threads() && ctx.vt_base() <= a < ctx.vt_base() + (
            ctx.geo().feat_dim as int) * 128 ==> #[trigger] smem_byte_writable(
                post.vclock[t],
                post.tma_acquired[t],
                post,
                a,
                false,
            ),
    ensures
        tc_inv_smem(ctx, post, g2),
{
    hide(tc_swz_half_addr);
    hide(smem_byte_readable);
    hide(smem_byte_writable);
    let mid = CtaState { threads: pre.threads, ..post };
    assert(cta_state_shapes(mid, ctx.n_threads())) by {
        reveal(tc_inv_shapes);
    }
    lemma_hopper_vclock_mono_smem(ctx, pre, mid, g);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_smem_parts(ctx, mid, g);
    lemma_smem_parts(ctx, post, g2);
    let geo = ctx.geo();
    assert forall|a: int| #[trigger]
        post.smem_unpublished_generic.dom().contains(a) implies spec_smem_write_observed(
        post,
        post.smem_unpublished_generic[a] as int,
        a,
    ) by {
        reveal(spec_smem_write_observed);
        assert(mid.smem_unpublished_generic.dom().contains(a));
    }
    lemma_hopper_qkv_mono(ctx, pre, post, g);
    assert forall|d: int, j: int|
        #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
        0 <= d < geo.feat_dim as int && 0 <= j < 64 implies hopper_vt_cell(ctx, post, g2, d, j) by {
        lemma_vt_cell_in_span(ctx, d, j);
        let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
        let gw = (d / 16) / tc_vt_spw(geo);
        assert forall|lane: int| 0 <= lane < 32 implies smem_byte_writable(
            #[trigger] post.vclock[32 * gw + lane],
            post.tma_acquired[32 * gw + lane],
            post,
            phys,
            false,
        ) && smem_byte_writable(
            post.vclock[32 * gw + lane],
            post.tma_acquired[32 * gw + lane],
            post,
            phys + 1,
            false,
        ) by {
            let t = 32 * gw + lane;
            assert(0 <= t < ctx.n_threads() && smem_byte_writable(
                post.vclock[t],
                post.tma_acquired[t],
                post,
                phys,
                false,
            ) && smem_byte_writable(post.vclock[t], post.tma_acquired[t], post, phys + 1, false));
        }
    }
}

} // verus!
