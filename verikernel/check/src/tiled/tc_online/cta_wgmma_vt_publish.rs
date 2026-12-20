//! Preserve input data and publish transposed cells at the proxy fence.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_smem_tiles::*;
use super::cta_wgmma_vt_fence::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_vt_fence_mem_inv(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g),
        tc_inv_barriers(ctx, pre, g),
        tc_inv_smem(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        g.q_phase is Ready,
        cta_state_shapes(post, ctx.n_threads()),
        pre.threads[t].pc == ctx.plan.lp.vt_fence_pc as nat,
        g2 == (TcCtaGhost { vt: TcVtGhost { fenced: g.vt.fenced.update(t, true), ..g.vt }, ..g }),
        post == (CtaState {
            threads: pre.threads.update(t, spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)),
            smem_last_write: spec_fence_next_last_write(pre, t, pre.vclock[t][t] + 1),
            smem_unpublished_generic: spec_fence_next_unpub(pre, t),
            barrier_released: next_barrier_released(pre, t),
            barrier_release_clock: next_barrier_release_clock(pre, t, pre.vclock[t][t] + 1),
            vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
            ..pre
        }),
    ensures
        tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2),
{
    hide(tma_swizzle_addr);
    hide(tc_swz_half_addr);
    hide(tc_hopper_wg_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_past_bar0(ctx, pre, g, t);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let clk = pre.vclock[t][t] + 1;
    lemma_vt_fence_epoch(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_wgmma_local_inv);
    reveal(spec_fence_next_unpub);
    reveal(spec_fence_next_last_write);
    reveal(spec_smem_write_observed);
    assert(tc_inv_barriers(ctx, post, g2)) by {
        reveal(tc_inv_barriers);
        touch(g.th[t]);
        assert forall|mb: int| #[trigger]
            pre.barriers.dom().contains(mb) implies post.barrier_released.get(mb)
            == pre.barrier_released.get(mb) && post.barrier_release_clock.get(mb)
            == pre.barrier_release_clock.get(mb) by {
            if mb != ctx.q_bar_addr() {
                let si = choose|si: nat|
                    si < geo.stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(
                        si,
                    ));
                touch(ctx.full_bar_addr(si));
            }
            assert(barrier_visible_to(pre, t, mb));
        }
        assert forall|u: int| 0 <= u < n implies post.vclock[0][u] >= pre.vclock[0][u] by {}
        touch(pre.threads[0]);
        touch(post.threads[0]);
        assert forall|u: int, mb: int|
            0 <= u < n && barrier_visible_to(pre, u, mb) implies #[trigger] barrier_visible_to(
            post,
            u,
            mb,
        ) by {
            assert(pre.barriers.dom().contains(mb));
            let w = pre.barrier_init_owner[mb] as int;
            assert(post.vclock[u][w] >= pre.vclock[u][w]);
        }
        assert(post.barrier_released.get(ctx.q_bar_addr()) == pre.barrier_released.get(
            ctx.q_bar_addr(),
        ));
        assert forall|si: nat| si < geo.stages implies {
            let fm = #[trigger] ctx.full_bar_addr(si);
            let em = ctx.empty_bar_addr(si);
            &&& post.barrier_released.get(fm) == pre.barrier_released.get(fm)
            &&& post.barrier_released.get(em) == pre.barrier_released.get(em)
        } by {
            assert(barrier_visible_to(pre, t, ctx.full_bar_addr(si)));
            assert(barrier_visible_to(pre, t, ctx.empty_bar_addr(si)));
        }
        lemma_vt_fence_barriers(ctx, pre, post, g, g2);
    }
    assert(tc_inv_smem(ctx, post, g2)) by {
        lemma_smem_parts(ctx, pre, g);
        lemma_smem_parts(ctx, post, g2);
        lemma_vt_input_tiles(ctx, pre, post, g);
        assert forall|a: int|
            !pre.smem_unpublished_generic.dom().contains(
                a,
            ) implies !post.smem_unpublished_generic.dom().contains(a)
            && #[trigger] post.smem_last_write.get(a) == pre.smem_last_write.get(a) by {}
        assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
            let o = post.smem_unpublished_generic[a] as int;
            0 <= o < n && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                post,
                o,
                a,
            )
        } by {
            assert(pre.smem_unpublished_generic.dom().contains(a) && !spec_smem_write_observed(
                pre,
                t,
                a,
            ));
            assert(post.smem_last_write[a] == pre.smem_last_write[a]);
        }
        assert forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies {
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            let gw = (d / 16) / tc_vt_spw(geo);
            let step_ord = ((d / 16) % tc_vt_spw(geo)) * 4 + (j / 16);
            !(step_ord < g2.vt.warps_done[gw] as int) ==> forall|lane: int|
                0 <= lane < 32 ==> (post.threads[32 * gw + lane].pc
                    >= ctx.plan.lp.vt_start_pc as nat && post.threads[32 * gw + lane].pc
                    < ctx.plan.lp.vt_fence_pc as nat && g2.th[32 * gw + lane].iter == g2.vt.iter)
                    ==> smem_byte_writable(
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
                )
        } by {
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            let gw = (d / 16) / tc_vt_spw(geo);
            if !(((d / 16) % tc_vt_spw(geo)) * 4 + (j / 16) < g2.vt.warps_done[gw] as int) {
                assert(!pre.smem_unpublished_generic.dom().contains(phys)
                    && !pre.smem_unpublished_generic.dom().contains(phys + 1));
                assert forall|lane: int|
                    0 <= lane < 32 && post.threads[32 * gw + lane].pc
                        >= ctx.plan.lp.vt_start_pc as nat && post.threads[32 * gw + lane].pc
                        < ctx.plan.lp.vt_fence_pc as nat && g2.th[32 * gw + lane].iter
                        == g2.vt.iter implies smem_byte_writable(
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
                    touch(pre.vclock[32 * gw + lane]);
                }
            }
        }
    }
}

} // verus!
