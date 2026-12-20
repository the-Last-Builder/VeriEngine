//! Barrier and shape preservation for Stage-1 control instructions.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::plan_types::*;
use super::types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Ghost-only transfer of `tc_inv_barriers` when `q_phase`, `slots`, and barrier cursors match.
pub proof fn lemma_barriers_ghost_eq(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_barriers(ctx, st, g),
        g2.q_phase == g.q_phase && g2.slots == g.slots,
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] g2.th[t]).q_waited == g.th[t].q_waited
                && g2.th[t].slot_laps == g.th[t].slot_laps && g2.th[t].empty_laps
                == g.th[t].empty_laps,
    ensures
        tc_inv_barriers(ctx, st, g2),
{
    hide(barrier_visible_to);
    hide(tma_has_acquired);
    hide(tc_pending_rem);
    reveal(tc_inv_barriers);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    touch(g.th[0]);
    touch(g2.th[0]);
    assert forall|t: int| #![trigger g2.th[t]] #![trigger st.threads[t]] 0 <= t < n implies {
        let gt = g2.th[t];
        &&& (st.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(
            st,
            t,
            ctx.q_bar_addr(),
        ) && (forall|si: nat|
            si < geo.stages ==> barrier_visible_to(st, t, #[trigger] ctx.full_bar_addr(si))
                && barrier_visible_to(st, t, ctx.empty_bar_addr(si))))
        &&& (gt.q_waited ==> st.consumer_cursor[t].get(ctx.q_bar_addr()) == Some(1nat)
            && tma_has_acquired(st.tma_acquired[t], ctx.q_bar_addr(), 0nat))
        &&& (!gt.q_waited ==> !st.consumer_cursor[t].dom().contains(ctx.q_bar_addr()))
        &&& (forall|si: nat|
            si < geo.stages ==> {
                let fm = #[trigger] ctx.full_bar_addr(si);
                let lap = gt.slot_laps[si as int];
                &&& (lap == 0 ==> !st.consumer_cursor[t].dom().contains(fm))
                &&& (lap > 0 ==> st.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(
                    st.tma_acquired[t],
                    fm,
                    (lap - 1) as nat,
                ))
            })
        &&& (t == 0 ==> forall|si: nat|
            si < geo.stages ==> {
                let em = #[trigger] ctx.empty_bar_addr(si);
                let lap = gt.empty_laps[si as int];
                &&& (lap == 0 ==> !st.consumer_cursor[0].dom().contains(em))
                &&& (lap > 0 ==> st.consumer_cursor[0].get(em) == Some(lap))
            })
    } by {
        touch(g.th[t]);
        assert forall|si: nat| si < geo.stages implies {
            let fm = #[trigger] ctx.full_bar_addr(si);
            let em = ctx.empty_bar_addr(si);
            let lap = g2.th[t].slot_laps[si as int];
            &&& (st.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(st, t, fm)
                && barrier_visible_to(st, t, em))
            &&& (lap == 0 ==> !st.consumer_cursor[t].dom().contains(fm))
            &&& (lap > 0 ==> st.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(
                st.tma_acquired[t],
                fm,
                (lap - 1) as nat,
            ))
        } by {
            touch(ctx.full_bar_addr(si));
        }
        if t == 0 {
            assert forall|si: nat| si < geo.stages implies {
                let em = #[trigger] ctx.empty_bar_addr(si);
                let lap = g2.th[0].empty_laps[si as int];
                (lap == 0 ==> !st.consumer_cursor[0].dom().contains(em)) && (lap > 0
                    ==> st.consumer_cursor[0].get(em) == Some(lap))
            } by {
                touch(ctx.empty_bar_addr(si));
            }
        }
    }
}

/// Shared `tc_inv_{shapes,barriers,events}` preservation for Stage-1 warpgroup ops.
pub proof fn lemma_s1_wg_shapes_barriers(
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
        s1_fence_pc(ctx) as nat <= wg_spc.1 <= s1_commit_pc(ctx) as nat,
        pre.threads[0].pc > ctx.plan.pcs.bar0_pc as nat,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_barriers(ctx, pre, g),
        tc_inv_events(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi && g2.row_scores
            == g.row_scores,
        g2.vt.warps_done.len() == ctx.n_threads() / 32 && g2.vt.fenced.len() == ctx.n_threads(),
        g2.th.len() == ctx.n_threads(),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> {
                let gt = g.th[t];
                let gt2 = #[trigger] g2.th[t];
                &&& gt2.iter == gt.iter && gt2.q_waited == gt.q_waited
                &&& gt2.slot_laps == gt.slot_laps && gt2.empty_laps == gt.empty_laps
                &&& gt2.s1_dots.len() == ctx.geo().s_reg_count() && gt2.s_scaled == gt.s_scaled
                &&& gt2.p_f32 == gt.p_f32 && gt2.p_bf16 == gt.p_bf16
                &&& gt2.o_acc == gt.o_acc && gt2.o_tile == gt.o_tile
                &&& gt2.o_norm_f32 == gt.o_norm_f32 && gt2.o_out_bf16 == gt.o_out_bf16
            },
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg_spc.0 + lt]).pc == wg_spc.1,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]) == (if 128 * wg_spc.0 <= t
                < 128 * wg_spc.0 + 128 {
                spec_with_pc(pre.threads[t], wg_spc.1 + 1)
            } else {
                pre.threads[t]
            }),
        post.events == pre.events && post.global_ideal == pre.global_ideal && post.barriers
            == pre.barriers,
        post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
            == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock && post.barrier_phase_vclock
            == pre.barrier_phase_vclock,
        post.barrier_phase_tma == pre.barrier_phase_tma && post.consumer_cursor
            == pre.consumer_cursor,
        post.pending_loads == pre.pending_loads && post.bar_epoch == pre.bar_epoch,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history,
        post.wg_branch_history == pre.wg_branch_history && post.wg_reg_cap == pre.wg_reg_cap,
        forall|t: int, u: int|
            0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u]
                >= pre.vclock[t][u],
        forall|t: int, mb: int|
            0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
    ensures
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
{
    hide(tc_scaled_score);
    hide(spec_state_well_formed);
    hide(spec_state_reg_counts_match);
    hide(barrier_visible_to);
    hide(tma_has_acquired);
    hide(tc_pending_rem);
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    let n = ctx.n_threads();
    let pcs = ctx.plan.pcs;
    let wg = wg_spc.0;
    assert forall|t: int| 0 <= t < n implies ((#[trigger] post.threads[t]).pc > pcs.bar0_pc as nat)
        == (pre.threads[t].pc > pcs.bar0_pc as nat) by {
        if 128 * wg <= t < 128 * wg + 128 {
            touch(pre.threads[128 * wg + (t - 128 * wg)]);
        }
    }
    assert(post.threads[0].pc > pcs.bar0_pc as nat) by {
        touch((pre.threads[0], post.threads[0]));
    }
    assert(tc_inv_shapes(ctx, post, g2)) by {
        reveal(tc_inv_shapes);
        assert forall|t: int| 0 <= t < n implies {
            let th = #[trigger] post.threads[t];
            let gt = g2.th[t];
            &&& th.pc < ctx.lines().len() && spec_state_well_formed(th)
                && spec_state_reg_counts_match(th, &ctx.p)
            &&& gt.iter <= ctx.num_iters()
            &&& gt.slot_laps.len() == ctx.geo().stages as nat && gt.empty_laps.len()
                == ctx.geo().stages as nat
            &&& gt.s1_dots.len() == ctx.geo().s_reg_count() && gt.s_scaled.len()
                == ctx.geo().s_reg_count()
            &&& gt.p_f32.len() == ctx.geo().s_reg_count() && gt.p_bf16.len()
                == ctx.geo().s_reg_count()
            &&& gt.o_acc.len() == ctx.geo().o_reg_count() && gt.o_tile.len()
                == ctx.geo().o_reg_count()
            &&& gt.o_norm_f32.len() == ctx.geo().o_reg_count() && gt.o_out_bf16.len()
                == ctx.geo().o_reg_count()
            &&& post.bar_epoch[t] == tc_bar_epoch_of(ctx, gt.iter, th.pc)
            &&& post.block_branch_history[t] == tc_hist_of(
                ctx,
                gt.iter,
                th.pc,
                CollectiveScope::Block,
            )
            &&& post.warp_branch_history[t] == tc_hist_of(
                ctx,
                gt.iter,
                th.pc,
                CollectiveScope::Warp,
            )
            &&& post.wg_branch_history[t] == tc_hist_of(
                ctx,
                gt.iter,
                th.pc,
                CollectiveScope::Warpgroup,
            )
            &&& (t > 0 ==> th.mem == ctx.mem)
            &&& (t == 0 && (forall|ti: int|
                0 <= ti < (ctx.geo().n_wgs * ctx.geo().d_halves) as int
                    ==> !#[trigger] g2.epi.store_retired[ti]) ==> th.mem == ctx.mem)
        } by {
            touch((pre.threads[t], g2.th[t]));
            if 128 * wg <= t < 128 * wg + 128 {
                touch(pre.threads[128 * wg + (t - 128 * wg)]);
                lemma_hopper_wf_set_reg(
                    &ctx.p,
                    pre.threads[t],
                    ctx.plan.regs.d0,
                    ctx.plan.regs.desc_k,
                    0,
                    wg_spc.1 + 1,
                );
            }
        }
    }
    lemma_hopper_vclock_mono_barriers(ctx, pre, post, g);
    assert(g.th.len() == n && g2.th.len() == n) by {
        reveal(tc_inv_shapes);
    }
    lemma_barriers_ghost_eq(ctx, post, g, g2);
    assert(tc_inv_events(ctx, post, g2)) by {
        reveal(tc_inv_events);
    }
}

} // verus!
