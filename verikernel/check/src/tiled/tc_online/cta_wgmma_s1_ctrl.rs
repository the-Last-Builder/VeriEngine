//! Hopper (`TcBackend::Wgmma`) Stage-1 warpgroup control step proofs:
//! shared Stage-1 `shapes`/`barriers`/`events`/`threads` helpers,
//! `WgmmaFence` (`s1_fence_pc`), and `WgmmaCommitGroup` (`s1_commit_pc`).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_s1_commit::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_spec::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use super::types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Ghost-only transfer of `tc_inv_barriers` when `q_phase`, `slots`, and barrier cursors match.
pub proof fn lemma_barriers_ghost_eq(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_barriers(ctx, st, g),
        g2.q_phase == g.q_phase && g2.slots == g.slots,
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        forall|t: int| 0 <= t < ctx.n_threads() ==>
            (#[trigger] g2.th[t]).q_waited == g.th[t].q_waited
                && g2.th[t].slot_laps == g.th[t].slot_laps
                && g2.th[t].empty_laps == g.th[t].empty_laps,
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
    assert forall|t: int| #![trigger g2.th[t]] #![trigger st.threads[t]]
        0 <= t < n implies {
        let gt = g2.th[t];
        &&& (st.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(st, t, ctx.q_bar_addr())
            && (forall|si: nat| si < geo.stages ==> barrier_visible_to(st, t, #[trigger] ctx.full_bar_addr(si))
                && barrier_visible_to(st, t, ctx.empty_bar_addr(si))))
        &&& (gt.q_waited ==> st.consumer_cursor[t].get(ctx.q_bar_addr()) == Some(1nat) && tma_has_acquired(st.tma_acquired[t], ctx.q_bar_addr(), 0nat))
        &&& (!gt.q_waited ==> !st.consumer_cursor[t].dom().contains(ctx.q_bar_addr()))
        &&& (forall|si: nat| si < geo.stages ==> {
            let fm = #[trigger] ctx.full_bar_addr(si);
            let lap = gt.slot_laps[si as int];
            &&& (lap == 0 ==> !st.consumer_cursor[t].dom().contains(fm))
            &&& (lap > 0 ==> st.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(st.tma_acquired[t], fm, (lap - 1) as nat))
        })
        &&& (t == 0 ==> forall|si: nat| si < geo.stages ==> {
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
            &&& (st.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(st, t, fm) && barrier_visible_to(st, t, em))
            &&& (lap == 0 ==> !st.consumer_cursor[t].dom().contains(fm))
            &&& (lap > 0 ==> st.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(st.tma_acquired[t], fm, (lap - 1) as nat))
        } by {
            touch(ctx.full_bar_addr(si));
        }
        if t == 0 {
            assert forall|si: nat| si < geo.stages implies {
                let em = #[trigger] ctx.empty_bar_addr(si);
                let lap = g2.th[0].empty_laps[si as int];
                (lap == 0 ==> !st.consumer_cursor[0].dom().contains(em))
                    && (lap > 0 ==> st.consumer_cursor[0].get(em) == Some(lap))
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
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg_spc.0 < ctx.geo().n_wgs as int,
        s1_fence_pc(ctx) as nat <= wg_spc.1 <= s1_commit_pc(ctx) as nat,
        pre.threads[0].pc > ctx.plan.pcs.bar0_pc as nat,
        tc_inv_shapes(ctx, pre, g), tc_inv_barriers(ctx, pre, g), tc_inv_events(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi && g2.row_scores == g.row_scores,
        g2.vt.warps_done.len() == ctx.n_threads() / 32 && g2.vt.fenced.len() == ctx.n_threads(),
        g2.th.len() == ctx.n_threads(),
        forall|t: int| 0 <= t < ctx.n_threads() ==> {
            let gt = g.th[t];
            let gt2 = #[trigger] g2.th[t];
            &&& gt2.iter == gt.iter && gt2.q_waited == gt.q_waited
            &&& gt2.slot_laps == gt.slot_laps && gt2.empty_laps == gt.empty_laps
            &&& gt2.s1_dots.len() == ctx.geo().s_reg_count() && gt2.s_scaled == gt.s_scaled
            &&& gt2.p_f32 == gt.p_f32 && gt2.p_bf16 == gt.p_bf16
            &&& gt2.o_acc == gt.o_acc && gt2.o_tile == gt.o_tile
            &&& gt2.o_norm_f32 == gt.o_norm_f32 && gt2.o_out_bf16 == gt.o_out_bf16
        },
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg_spc.0 + lt]).pc == wg_spc.1,
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]) == (if 128 * wg_spc.0 <= t < 128 * wg_spc.0 + 128 {
            spec_with_pc(pre.threads[t], wg_spc.1 + 1)
        } else {
            pre.threads[t]
        }),
        post.events == pre.events && post.global_ideal == pre.global_ideal && post.barriers == pre.barriers,
        post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock && post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.barrier_phase_tma == pre.barrier_phase_tma && post.consumer_cursor == pre.consumer_cursor,
        post.pending_loads == pre.pending_loads && post.bar_epoch == pre.bar_epoch,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history == pre.warp_branch_history,
        post.wg_branch_history == pre.wg_branch_history && post.wg_reg_cap == pre.wg_reg_cap,
        forall|t: int, u: int| 0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int| 0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
            post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb],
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
    assert forall|t: int| 0 <= t < n implies
        ((#[trigger] post.threads[t]).pc > pcs.bar0_pc as nat) == (pre.threads[t].pc > pcs.bar0_pc as nat) by {
        if 128 * wg <= t < 128 * wg + 128 { touch(pre.threads[128 * wg + (t - 128 * wg)]); }
    }
    assert(post.threads[0].pc > pcs.bar0_pc as nat) by { touch((pre.threads[0], post.threads[0])); }
    assert(tc_inv_shapes(ctx, post, g2)) by {
        reveal(tc_inv_shapes);
        assert forall|t: int| 0 <= t < n implies {
            let th = #[trigger] post.threads[t];
            let gt = g2.th[t];
            &&& th.pc < ctx.lines().len() && spec_state_well_formed(th) && spec_state_reg_counts_match(th, &ctx.p)
            &&& gt.iter <= ctx.num_iters()
            &&& gt.slot_laps.len() == ctx.geo().stages as nat && gt.empty_laps.len() == ctx.geo().stages as nat
            &&& gt.s1_dots.len() == ctx.geo().s_reg_count() && gt.s_scaled.len() == ctx.geo().s_reg_count()
            &&& gt.p_f32.len() == ctx.geo().s_reg_count() && gt.p_bf16.len() == ctx.geo().s_reg_count()
            &&& gt.o_acc.len() == ctx.geo().o_reg_count() && gt.o_tile.len() == ctx.geo().o_reg_count()
            &&& gt.o_norm_f32.len() == ctx.geo().o_reg_count() && gt.o_out_bf16.len() == ctx.geo().o_reg_count()
            &&& post.bar_epoch[t] == tc_bar_epoch_of(ctx, gt.iter, th.pc)
            &&& post.block_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Block)
            &&& post.warp_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warp)
            &&& post.wg_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warpgroup)
            &&& (t > 0 ==> th.mem == ctx.mem)
            &&& (t == 0 && (forall|ti: int| 0 <= ti < (ctx.geo().n_wgs * ctx.geo().d_halves) as int ==> !#[trigger] g2.epi.store_retired[ti]) ==> th.mem == ctx.mem)
        } by {
            touch((pre.threads[t], g2.th[t]));
            if 128 * wg <= t < 128 * wg + 128 {
                touch(pre.threads[128 * wg + (t - 128 * wg)]);
                lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], ctx.plan.regs.d0, ctx.plan.regs.desc_k, 0, wg_spc.1 + 1);
            }
        }
    }
    lemma_hopper_vclock_mono_barriers(ctx, pre, post, g);
    assert(g.th.len() == n && g2.th.len() == n) by { reveal(tc_inv_shapes); }
    lemma_barriers_ghost_eq(ctx, post, g, g2);
    assert(tc_inv_events(ctx, post, g2)) by { reveal(tc_inv_events); }
}

proof fn lemma_s1_wg_th_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, t: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        s1_fence_pc(ctx) as nat <= pre.threads[t].pc <= s1_commit_pc(ctx) as nat,
        post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1),
        post.ideal_regs[t] == pre.ideal_regs[t] && post.packed_regs[t] == pre.packed_regs[t] && post.global_ideal == pre.global_ideal,
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi && g2.row_scores == g.row_scores,
        g2.th[t].iter == g.th[t].iter && g2.th[t].q_waited == g.th[t].q_waited
            && g2.th[t].slot_laps == g.th[t].slot_laps && g2.th[t].empty_laps == g.th[t].empty_laps
            && g2.th[t].s_scaled == g.th[t].s_scaled && g2.th[t].p_f32 == g.th[t].p_f32 && g2.th[t].p_bf16 == g.th[t].p_bf16
            && g2.th[t].o_acc == g.th[t].o_acc && g2.th[t].o_tile == g.th[t].o_tile
            && g2.th[t].o_norm_f32 == g.th[t].o_norm_f32 && g2.th[t].o_out_bf16 == g.th[t].o_out_bf16,
        tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t),
    ensures
        tc_th_persist_ok(ctx, post, g2, t) && tc_th_loop_ok(ctx, post, g2, t),
{
    lemma_hopper_pcs_order(ctx);
}

/// Isolated `tc_inv_threads` preservation for Stage-1 warpgroup ops.
pub proof fn lemma_s1_wg_threads(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    wg_spc: (int, nat),
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg_spc.0 < ctx.geo().n_wgs as int,
        s1_fence_pc(ctx) as nat <= wg_spc.1 <= s1_commit_pc(ctx) as nat,
        tc_inv_threads(ctx, pre, g),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi && g2.row_scores == g.row_scores,
        post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs && post.global_ideal == pre.global_ideal,
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg_spc.0 + lt]).pc == wg_spc.1,
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]) == (if 128 * wg_spc.0 <= t < 128 * wg_spc.0 + 128 {
            spec_with_pc(pre.threads[t], wg_spc.1 + 1)
        } else {
            pre.threads[t]
        }),
        forall|t: int| 0 <= t < ctx.n_threads() ==> {
            let gt = g.th[t];
            let gt2 = #[trigger] g2.th[t];
            &&& gt2.iter == gt.iter && gt2.q_waited == gt.q_waited
            &&& gt2.slot_laps == gt.slot_laps && gt2.empty_laps == gt.empty_laps
            &&& gt2.s_scaled == gt.s_scaled && gt2.p_f32 == gt.p_f32 && gt2.p_bf16 == gt.p_bf16
            &&& gt2.o_acc == gt.o_acc && gt2.o_tile == gt.o_tile
            &&& gt2.o_norm_f32 == gt.o_norm_f32 && gt2.o_out_bf16 == gt.o_out_bf16
            &&& (!(128 * wg_spc.0 <= t < 128 * wg_spc.0 + 128) ==> gt2 == gt)
        },
    ensures
        tc_inv_threads(ctx, post, g2),
{
    hide(tc_th_prologue_ok);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_threads);
    let n = ctx.n_threads();
    let pcs = ctx.plan.pcs;
    let wg = wg_spc.0;
    assert forall|t: int| 0 <= t < n implies {
        let pc = (#[trigger] post.threads[t]).pc;
        if pc < pcs.loop_hdr_pc as nat { tc_th_prologue_ok(ctx, post, g2, t) }
        else if pc < pcs.loop_exit_pc as nat { tc_th_persist_ok(ctx, post, g2, t) && tc_th_loop_ok(ctx, post, g2, t) }
        else { tc_th_persist_ok(ctx, post, g2, t) && tc_th_epi_ok(ctx, post, g2, t) }
    } by {
        touch((pre.threads[t], g2.th[t]));
        if 128 * wg <= t < 128 * wg + 128 {
            touch(pre.threads[128 * wg + (t - 128 * wg)]);
            lemma_s1_wg_th_step(ctx, pre, post, g, g2, t);
        } else {
            lemma_hopper_th_unchanged(ctx, pre, post, g, g2, t);
        }
    }
}

/// Stage-1 `WgmmaFence` step at `s1_fence_pc(ctx)`: existence, uniqueness, and preservation.
pub proof fn lemma_hopper_s1_step_fence(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, wg: int) -> (post: CtaState)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s1_fence_pc(ctx) as nat,
    ensures
        hopper_wg_env(ctx).step_wg(pre, post, wg, s1_fence_pc(ctx) as nat),
        forall|p2: CtaState| #[trigger] hopper_wg_env(ctx).step_wg(pre, p2, wg, s1_fence_pc(ctx) as nat) ==> p2 == post,
        tc_cta_inv(ctx, post, g),
        tc_wgmma_local_inv(ctx, post, g),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_extract_s1_valid(ctx);
    let pf = s1_fence_pc(ctx) as nat;
    let leader = 128 * wg;
    lemma_wg_same_iter(ctx, pre, g, wg, pf);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.vt.warps_done.len() == ctx.n_threads() / 32
        && g.vt.fenced.len() == ctx.n_threads() && g.th.len() == ctx.n_threads()
        && (forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] g.th[t]).s1_dots.len() == ctx.geo().s_reg_count())) by {
        reveal(tc_inv_shapes);
        assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] g.th[t]).s1_dots.len() == ctx.geo().s_reg_count() by {
            touch(pre.threads[t]);
        }
    }
    assert(pre.threads[128 * wg + 0] == pre.threads[leader]);
    lemma_hopper_past_bar0(ctx, pre, g, leader);
    let post = lemma_wg_step_fence(hopper_wg_env(ctx), pre, wg, pf);
    lemma_s1_wg_shapes_barriers(ctx, pre, post, g, g, (wg, pf));
    lemma_s1_wg_threads(ctx, pre, post, g, g, (wg, pf));
    assert forall|t: int| 0 <= t < ctx.n_threads() implies
        ((#[trigger] post.threads[t]).pc > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[t].pc > ctx.plan.lp.vt_bar_post_pc as nat)
        && ((ctx.plan.lp.vt_start_pc as nat <= post.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)
            ==> (ctx.plan.lp.vt_start_pc as nat <= pre.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)) by {
        if leader <= t < leader + 128 { touch(pre.threads[128 * wg + (t - leader)]); }
    }
    lemma_hopper_vclock_mono_smem(ctx, pre, post, g);
    assert(tc_inv_pending(ctx, post, g)) by { reveal(tc_inv_pending); }
    reveal(tc_wgmma_local_inv);
    lemma_hopper_wg_global_vt_frame(ctx, pre, post, g, g, (wg, pf));
    assert forall|wg2: int| 0 <= wg2 < ctx.geo().n_wgs as int implies #[trigger] tc_hopper_wg_ok(ctx, post, g, wg2) by {
        if wg2 != wg {
            lemma_hopper_wg_other_preserved(ctx, pre, post, g, g, wg2);
        } else {
            let wgc = tc_wgmma_ops_per_iter(ctx.geo());
            let iter = g.th[leader].iter;
            assert(tc_hopper_wg_ok(ctx, pre, g, wg));
            touch((pre.threads[leader], post.threads[leader]));
            assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int)) by (nonlinear_arith);
            lemma_mod_multiples_vanish(iter as int, 0, wgc as int);
            lemma_mod_multiples_vanish(iter as int, 1, wgc as int);
            lemma_small_mod(0nat, wgc);
            lemma_small_mod(1nat, wgc);
            assert forall|lt: int| #![trigger post.threads[leader + lt]] 0 <= lt < 128 implies
                tc_s1_desc_regs_ok(ctx, post, g, leader + lt) by {
                touch(pre.threads[128 * wg + lt]);
                lemma_s1_desc_regs_wg_adv(ctx, pre, post, g, g, leader + lt);
            }
        }
    }
    post
}

/// Stage-1 `WgmmaCommitGroup` step at `s1_commit_pc(ctx)`: existence, uniqueness, and
/// preservation (including `n_wgs == 1` `g.vt` reset & `V_T` writability handoff).
pub proof fn lemma_hopper_s1_step_commit(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s1_commit_pc(ctx) as nat,
    ensures
        hopper_wg_env(ctx).step_wg(pre, res.0, wg, s1_commit_pc(ctx) as nat),
        forall|p2: CtaState| #[trigger] hopper_wg_env(ctx).step_wg(pre, p2, wg, s1_commit_pc(ctx) as nat) ==> p2 == res.0,
        tc_cta_inv(ctx, res.0, res.1),
        tc_wgmma_local_inv(ctx, res.0, res.1),
{
    hide(tma_swizzle_addr);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    hide(tc_hopper_global_ok);
    hide(tc_hopper_vt_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_extract_s1_valid(ctx);
    let p_c = s1_commit_pc(ctx) as nat;
    let leader = 128 * wg;
    let geo = ctx.geo();
    let n = ctx.n_threads();
    lemma_wg_same_iter(ctx, pre, g, wg, p_c);
    assert(cta_state_shapes(pre, n) && g.vt.warps_done.len() == n / 32 && g.vt.fenced.len() == n && g.th.len() == n
        && (forall|t: int| 0 <= t < n ==> (#[trigger] g.th[t]).s1_dots.len() == geo.s_reg_count())) by {
        reveal(tc_inv_shapes);
        assert forall|t: int| 0 <= t < n implies (#[trigger] g.th[t]).s1_dots.len() == geo.s_reg_count() by { touch(pre.threads[t]); }
    }
    assert(pre.threads[128 * wg + 0] == pre.threads[leader]);
    lemma_hopper_past_bar0(ctx, pre, g, leader);
    let post = lemma_wg_step_commit(hopper_wg_env(ctx), pre, wg, p_c);
    let g2 = if geo.n_wgs == 1 {
        TcCtaGhost {
            vt: TcVtGhost { iter: g.th[0].iter, warps_done: Seq::new(4nat, |_: int| 0nat), fenced: Seq::new(128nat, |_: int| false), ready: false },
            ..g
        }
    } else { g };
    lemma_s1_wg_shapes_barriers(ctx, pre, post, g, g2, (wg, p_c));
    lemma_s1_wg_threads(ctx, pre, post, g, g2, (wg, p_c));
    lemma_s1_commit_pending_ok(ctx, pre, post, g, g2, wg);
    reveal(tc_wgmma_local_inv);
    if geo.n_wgs == 2 {
        assert forall|t: int| 0 <= t < n implies
            ((#[trigger] post.threads[t]).pc > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[t].pc > ctx.plan.lp.vt_bar_post_pc as nat)
            && ((ctx.plan.lp.vt_start_pc as nat <= post.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)
                ==> (ctx.plan.lp.vt_start_pc as nat <= pre.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)) by {
            if leader <= t < leader + 128 { assert(pre.threads[128 * wg + (t - leader)] == pre.threads[t]); }
        }
        lemma_hopper_vclock_mono_smem(ctx, pre, post, g);
        lemma_hopper_wg_global_vt_frame(ctx, pre, post, g, g2, (wg, p_c));
    } else {
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] pre.threads[t]).pc == p_c && g.th[t].iter == g.th[0].iter by {
            assert(pre.threads[128 * wg + t] == pre.threads[t] && pre.wg_branch_history[128 * wg + t] == pre.wg_branch_history[0]);
        }
        lemma_s1_commit_nwg1_vt(ctx, pre, post, g, g2);
    }
    assert forall|wg2: int| 0 <= wg2 < geo.n_wgs as int implies #[trigger] tc_hopper_wg_ok(ctx, post, g2, wg2) by {
        lemma_wg_pending_commit(pre.pending_wgmmas, wg as nat, pre.next_wgmma_group[wg], wg2 as nat);
        if wg2 != wg {
            lemma_hopper_wg_other_preserved(ctx, pre, post, g, g2, wg2);
        } else {
            let wgc = tc_wgmma_ops_per_iter(geo);
            let n_s = (4 * geo.d_halves) as nat;
            let iter = g.th[leader].iter;
            let sub0 = tc_wg_sub_epoch(ctx, p_c);
            let sub1 = tc_wg_sub_epoch(ctx, p_c + 1);
            assert(sub0 == n_s + 1 && sub1 == n_s + 2 && sub1 < wgc);
            assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int)) by (nonlinear_arith);
            lemma_mod_multiples_vanish(iter as int, sub0 as int, wgc as int);
            lemma_mod_multiples_vanish(iter as int, sub1 as int, wgc as int);
            lemma_small_mod(sub0, wgc);
            lemma_small_mod(sub1, wgc);
            assert(tc_hopper_wg_ok(ctx, pre, g, wg));
            assert(pre.threads[leader + 0] == pre.threads[leader] && post.threads[leader + 0] == post.threads[leader]);
            let wgp1 = wg_pending(post.pending_wgmmas, wg as nat);
            assert forall|pi: int| 0 <= pi < n_s implies (#[trigger] wgp1[pi]).group_id == Some((post.next_wgmma_group[wg] - 1) as nat) by {
                assert(wg_pending(pre.pending_wgmmas, wg as nat)[pi] == wg_pending(pre.pending_wgmmas, wg as nat)[pi]);
            }
        }
    }
    (post, g2)
}

} // verus!
