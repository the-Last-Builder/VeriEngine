//! Publication and visibility of transpose writes at the proxy fence.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_ctrl::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_smem_tiles::*;
use super::cta_wgmma_spec::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_model::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use super::types::*;
use super::v_transpose_addr::*;
use super::v_transpose_hopper::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::SwizzleKind;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_vt_fence_epoch(ctx: TcCtaCtx)
    requires ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
    ensures
        tc_vt_warp_epoch_of(ctx, ctx.plan.lp.vt_fence_pc as nat) == 8 * tc_vt_spw(ctx.geo()),
        ctx.plan.lp.vt_fence_pc >= vt_strip_pc(ctx, 0) + 69,
        tc_vt_spw(ctx.geo()) == 2 ==> ctx.plan.lp.vt_fence_pc >= vt_strip_pc(ctx, 1) + 69,
        tc_vt_warp_epoch_of(ctx, ctx.plan.lp.vt_bar_post_pc as nat) == 8 * tc_vt_spw(ctx.geo()),
{
    hide(super::plan_pat::swizzled_xor128b_at);
    lemma_hopper_pcs_order(ctx);
    lemma_extract_vt_valid(ctx);
}

/// A proxy fence preserves the visible barrier generations and consumer cursors.
proof fn lemma_vt_fence_barriers(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        tc_inv_barriers(ctx, pre, g), g.q_phase is Ready,
        g2.q_phase == g.q_phase && g2.th == g.th && g2.slots == g.slots,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma,
        post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor,
        post.pending_loads == pre.pending_loads,
        (post.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat) == (pre.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat),
        forall|u: int| 0 <= u < ctx.n_threads() && (#[trigger] post.threads[u]).pc > ctx.plan.pcs.bar0_pc ==>
            pre.threads[u].pc > ctx.plan.pcs.bar0_pc,
        forall|u: int| 0 <= u < ctx.n_threads() ==> post.vclock[0][u] >= pre.vclock[0][u],
        forall|u: int, mb: int| 0 <= u < ctx.n_threads() && barrier_visible_to(pre, u, mb) ==> #[trigger] barrier_visible_to(post, u, mb),
        post.barrier_released.get(ctx.q_bar_addr()) == pre.barrier_released.get(ctx.q_bar_addr()),
        forall|si: nat| si < ctx.geo().stages ==> {
            let fm = #[trigger] ctx.full_bar_addr(si);
            let em = ctx.empty_bar_addr(si);
            &&& post.barrier_released.get(fm) == pre.barrier_released.get(fm)
            &&& post.barrier_released.get(em) == pre.barrier_released.get(em)
        },
    ensures tc_inv_barriers(ctx, post, g2),
{
    hide(barrier_visible_to);
    hide(tma_has_acquired);
    hide(tc_pending_rem);
    reveal(tc_inv_barriers);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    super::cta_wgmma_arrive_frame::lemma_barrier_cursors(ctx, pre, post, g);
    touch(g.th[0]);
    touch(g2.th[0]);
    assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] #![trigger ctx.empty_bar_addr(si)]
        #![trigger g2.slots[si as int]] si < geo.stages implies {
        let fm = ctx.full_bar_addr(si);
        let em = ctx.empty_bar_addr(si);
        &&& post.barrier_released.get(fm) == pre.barrier_released.get(fm)
        &&& post.barrier_released.get(em) == pre.barrier_released.get(em)
        &&& match g2.slots[si as int] {
            TcSlotPhase::Filling { ep, .. } if ep > 0 =>
                (forall|u: int| 0 <= u < n ==> post.vclock[0][u] >= post.barrier_phase_vclock[(em, (ep - 1) as nat)][u])
                    && tma_has_acquired(post.tma_acquired[0], fm, (ep - 1) as nat),
            _ => true,
        }
    } by {
        touch(ctx.full_bar_addr(si));
        touch(g.slots[si as int]);
    }
    assert(tc_inv_barriers(ctx, post, g2));
}

/// Isolated `tc_inv_barriers` + `tc_inv_smem` + `tc_hopper_{global,vt}_ok` helper for `vt_fence_pc`.
proof fn lemma_vt_fence_cells(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g), tc_inv_barriers(ctx, pre, g),
        tc_inv_smem(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g), g.q_phase is Ready,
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
        forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < ctx.geo().feat_dim as int && 0 <= j < 64 ==> vt_unpub_cell_ok(ctx, post, g2, d, j),
{
    hide(tc_vt_warp_epoch_of);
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
    let gw_t = t / 32;
    let ln_t = t % 32;
    touch(pre.threads[0]);
    touch(pre.threads[t]);
    assert forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
        0 <= d < geo.feat_dim as int && 0 <= j < 64 implies vt_unpub_cell_ok(ctx, post, g2, d, j) by {
        assert(vt_unpub_cell_ok(ctx, pre, g, d, j));
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            let gw = (d / 16) / tc_vt_spw(geo);
            if gw == gw_t {
                assert(g2.vt.fenced[32 * gw + ln_t]);
                if pre.smem_unpublished_generic.dom().contains(phys) {
                    assert(!(exists|l: int| 0 <= l < 32 && #[trigger] g.vt.fenced[32 * gw + l]));
                    assert(spec_smem_write_observed(pre, 32 * gw + ln_t, phys));
                }
                if pre.smem_unpublished_generic.dom().contains(phys + 1) {
                    assert(!(exists|l: int| 0 <= l < 32 && #[trigger] g.vt.fenced[32 * gw + l]));
                    assert(spec_smem_write_observed(pre, 32 * gw + ln_t, phys + 1));
                }
            } else {
                assert forall|l: int| 0 <= l < 32 implies (#[trigger] g2.vt.fenced[32 * gw + l]) == g.vt.fenced[32 * gw + l] by {}
                if post.smem_unpublished_generic.dom().contains(phys) || post.smem_unpublished_generic.dom().contains(phys + 1) {
                    assert(!(exists|l: int| 0 <= l < 32 && #[trigger] g.vt.fenced[32 * gw + l]));
                    assert(!(exists|l: int| 0 <= l < 32 && #[trigger] g2.vt.fenced[32 * gw + l]));
                    assert forall|a: int| (a == phys || a == phys + 1) && #[trigger] post.smem_unpublished_generic.dom().contains(a)
                        implies forall|l: int| 0 <= l < 32 ==> #[trigger] spec_smem_write_observed(post, 32 * gw + l, a) by {
                        assert(pre.smem_unpublished_generic.dom().contains(a));
                        assert(post.smem_last_write.get(a) == pre.smem_last_write.get(a));
                        assert forall|l: int| 0 <= l < 32 implies #[trigger] spec_smem_write_observed(post, 32 * gw + l, a) by {
                            assert(spec_smem_write_observed(pre, 32 * gw + l, a));
                            assert(post.vclock[32 * gw + l] == pre.vclock[32 * gw + l]);
                        }
                    }
                }
            }
    }
}

proof fn lemma_vt_fence_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g), tc_inv_barriers(ctx, pre, g),
        tc_inv_smem(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g), g.q_phase is Ready,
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
        tc_hopper_global_ok(ctx, post, g2),
        tc_hopper_vt_ok(ctx, post, g2),
{
    hide(tc_vt_warp_epoch_of);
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
    lemma_vt_fence_cells(ctx, pre, post, g, g2, t);
    assert(tc_hopper_global_ok(ctx, post, g2)) by {
        assert(post.threads[t].pc == ctx.plan.lp.vt_bar_post_pc as nat && post.vclock[t][t] == clk);
        assert forall|a: int| #[trigger] post.smem_last_write.dom().contains(a) implies {
            let (w, wclk) = post.smem_last_write[a];
            (w as int) < n && wclk <= post.vclock[w as int][w as int]
        } by {
            if pre.smem_unpublished_generic.dom().contains(a) && spec_smem_write_observed(pre, t, a) {
                assert(post.smem_last_write[a] == (t as nat, clk));
            } else {
                assert(pre.smem_last_write.dom().contains(a));
            }
        }
    }
    assert(tc_hopper_vt_ok(ctx, post, g2)) by {
        touch(pre.threads[t]);
        touch(pre.threads[0]);
        let gw_t = t / 32;
        let ln_t = t % 32;
        touch(g.vt.warps_done[gw_t]);
        touch(pre.threads[32 * gw_t + ln_t]);
        assert(tc_vt_warp_epoch_of(ctx, pre.threads[t].pc) == (8 * tc_vt_spw(geo)) as nat
            && g.vt.warps_done[gw_t] == (4 * tc_vt_spw(geo)) as nat);
        assert forall|gw: int| 0 <= gw < n / 32 implies
            tc_vt_warp_epoch_of(ctx, (#[trigger] post.threads[32 * gw]).pc) == tc_vt_warp_epoch_of(ctx, pre.threads[32 * gw].pc) by {}
        assert forall|gw: int, sl: int, j: int| 0 <= gw < n / 32 && 0 <= sl < tc_vt_spw(geo) && 0 <= j < 4
            && tc_vt_warp_epoch_of(ctx, post.threads[32 * gw].pc) == (2 * (sl * 4 + j) + 1) as nat
            implies #[trigger] tc_vt_loaded_tile_ok(ctx, post, g2, gw, sl, j) by {
            touch(g.vt.warps_done[gw]);
            assert(tc_vt_loaded_tile_ok(ctx, pre, g, gw, sl, j));
            assert(gw != gw_t);
            assert forall|l: int| 0 <= l < 32 implies #[trigger] post.threads[32 * gw + l] == pre.threads[32 * gw + l] by {}
        }
    }
}

proof fn lemma_vt_fence_mem_inv(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g), tc_inv_barriers(ctx, pre, g),
        tc_inv_smem(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g), g.q_phase is Ready,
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
        assert forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) implies
            post.barrier_released.get(mb) == pre.barrier_released.get(mb)
                && post.barrier_release_clock.get(mb) == pre.barrier_release_clock.get(mb) by {
            if mb != ctx.q_bar_addr() {
                let si = choose|si: nat| si < geo.stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(si));
                touch(ctx.full_bar_addr(si));
            }
            assert(barrier_visible_to(pre, t, mb));
        }
        assert forall|u: int| 0 <= u < n implies post.vclock[0][u] >= pre.vclock[0][u] by {}
        touch(pre.threads[0]);
        touch(post.threads[0]);
        assert forall|u: int, mb: int| 0 <= u < n && barrier_visible_to(pre, u, mb) implies
            #[trigger] barrier_visible_to(post, u, mb) by {
            assert(pre.barriers.dom().contains(mb));
            let w = pre.barrier_init_owner[mb] as int;
            assert(post.vclock[u][w] >= pre.vclock[u][w]);
        }
        assert(post.barrier_released.get(ctx.q_bar_addr()) == pre.barrier_released.get(ctx.q_bar_addr()));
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
        assert forall|a: int| !pre.smem_unpublished_generic.dom().contains(a) implies
            !post.smem_unpublished_generic.dom().contains(a) && post.smem_last_write.get(a) == pre.smem_last_write.get(a) by {}
        assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
            let o = post.smem_unpublished_generic[a] as int;
            0 <= o < n && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o, a)
        } by {
            assert(pre.smem_unpublished_generic.dom().contains(a) && !spec_smem_write_observed(pre, t, a));
            assert(post.smem_last_write[a] == pre.smem_last_write[a]);
        }
        assert forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies {
                let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
                let gw = (d / 16) / tc_vt_spw(geo);
                let step_ord = ((d / 16) % tc_vt_spw(geo)) * 4 + (j / 16);
                !(step_ord < g2.vt.warps_done[gw] as int) ==> forall|lane: int| 0 <= lane < 32 ==>
                    (post.threads[32 * gw + lane].pc >= ctx.plan.lp.vt_start_pc as nat
                        && post.threads[32 * gw + lane].pc < ctx.plan.lp.vt_fence_pc as nat
                        && g2.th[32 * gw + lane].iter == g2.vt.iter) ==>
                        smem_byte_writable(#[trigger] post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys, false)
                        && smem_byte_writable(post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys + 1, false)
            } by {
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            let gw = (d / 16) / tc_vt_spw(geo);
            if !(((d / 16) % tc_vt_spw(geo)) * 4 + (j / 16) < g2.vt.warps_done[gw] as int) {
                assert(!pre.smem_unpublished_generic.dom().contains(phys) && !pre.smem_unpublished_generic.dom().contains(phys + 1));
                assert forall|lane: int| 0 <= lane < 32 && post.threads[32 * gw + lane].pc >= ctx.plan.lp.vt_start_pc as nat
                    && post.threads[32 * gw + lane].pc < ctx.plan.lp.vt_fence_pc as nat
                    && g2.th[32 * gw + lane].iter == g2.vt.iter implies
                        smem_byte_writable(#[trigger] post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys, false)
                        && smem_byte_writable(post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys + 1, false) by {
                    touch(pre.vclock[32 * gw + lane]);
                }
            }
        }
    }
}

/// Deterministic `FenceProxyAsyncSharedCta` step at `vt_fence_pc` on thread `t`.
pub proof fn lemma_hopper_step_vt_fence(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        pre.threads[t].pc == ctx.plan.lp.vt_fence_pc as nat,
    ensures
        hopper_step_env(ctx).step_single(pre, res.0, t),
        forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == res.0,
        tc_cta_inv(ctx, res.0, res.1),
        tc_wgmma_local_inv(ctx, res.0, res.1),
{
    hide(tc_hopper_vt_ok);
    hide(tc_hopper_global_ok);
    hide(tc_hopper_wg_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_extract_vt_valid(ctx);
    assert(cta_state_shapes(pre, ctx.n_threads())) by { reveal(tc_inv_shapes); }
    lemma_vt_active(ctx, pre, g, t);
    let post = lemma_model_fence_proxy(hopper_step_env(ctx), pre, t);
    let g2 = TcCtaGhost { vt: TcVtGhost { fenced: g.vt.fenced.update(t, true), ..g.vt }, ..g };
    lemma_vt_fence_mem_inv(ctx, pre, post, g, g2, t);
    lemma_vt_fence_local(ctx, pre, post, g, g2, t);
    assert(tc_inv_shapes(ctx, post, g2)) by {
        reveal(tc_inv_shapes);
        touch(pre.threads[t]);
        lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], ctx.plan.regs.d0, ctx.plan.regs.desc_k, 0, pre.threads[t].pc + 1);
    }
    assert(tc_inv_pending(ctx, post, g2) && tc_inv_events(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        reveal(tc_inv_events);
    }
    assert(tc_inv_threads(ctx, post, g2)) by {
        reveal(tc_inv_threads);
        assert forall|u: int| 0 <= u < ctx.n_threads() implies {
            let upc = (#[trigger] post.threads[u]).pc;
            if upc < ctx.plan.pcs.loop_hdr_pc as nat { tc_th_prologue_ok(ctx, post, g2, u) }
            else if upc < ctx.plan.pcs.loop_exit_pc as nat { tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u) }
            else { tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u) }
        } by {
            touch(pre.threads[u]);
            if u != t { lemma_hopper_th_unchanged(ctx, pre, post, g, g2, u); }
        }
    }
    assert(tc_wgmma_local_inv(ctx, post, g2)) by {
        reveal(tc_wgmma_local_inv);
        lemma_vt_wg_frame(ctx, pre, post, g, g2);
    }
    (post, g2)
}

/// Invert `tc_swz_half_addr` on any byte `a` in `[vt_base, vt_base + feat_dim * 128)`.
pub proof fn lemma_vt_byte_to_cell(ctx: TcCtaCtx, a: int) -> (dj: (int, int))
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        ctx.vt_base() <= a < ctx.vt_base() + (ctx.geo().feat_dim as int) * 128,
    ensures
        0 <= dj.0 < ctx.geo().feat_dim as int && 0 <= dj.1 < 64,
        a == tc_swz_half_addr(ctx.vt_base(), dj.0, dj.1)
            || a == tc_swz_half_addr(ctx.vt_base(), dj.0, dj.1) + 1,
{
    hide(tma_swizzle_addr);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    let vb = ctx.vt_base();
    let ae = a - a % 2;
    let kind = SwizzleKind::Xor128B;
    let off = ae - vb;
    lemma_tma_tile_swizzle_match(kind, vb, off / 128, off % 128, ctx.geo().feat_dim as int, 128);
    lemma_tma_swizzle_involution(kind, ae);
    lemma_swizzle_intra16(kind, ae - ae % 16, ae % 16);
    let linear = tma_swizzle_addr(ae, kind) - vb;
    assert(linear % 2 == 0);
    (linear / 128, (linear % 128) / 2)
}

} // verus!
