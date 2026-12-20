//! Hopper (`TcBackend::Wgmma`) Stage-2 control & descriptor-offset step proofs:
//! `WgmmaFence` (`stage2_pc`), `AddU64Imm` (`stage2_pc + 2 * kb`), and
//! `WgmmaCommitGroup` (`stage2_pc + 8`).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_s1_ctrl::*;
pub use super::cta_wgmma_s2_desc::*;
use super::cta_wgmma_s2_pending::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
verus! {

/// Shared `tc_inv_{shapes,barriers,smem,pending,events,threads}` preservation for
/// Stage-2 `WgmmaFence` (`s2 + 0`) and `WgmmaCommitGroup` (`s2 + 8`).
pub proof fn lemma_s2_wg_cta_frame(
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
        ctx.plan.pcs.stage2_pc as nat <= wg_spc.1 < ctx.plan.lp.wgmma_wait_s2_pc as nat,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi
            && g2.row_scores == g.row_scores,
        g2.th.len() == ctx.n_threads(),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> {
                let gt = g.th[t];
                let gt2 = #[trigger] g2.th[t];
                &&& gt2.iter == gt.iter && gt2.q_waited == gt.q_waited
                &&& gt2.slot_laps == gt.slot_laps && gt2.empty_laps == gt.empty_laps
                &&& gt2.s1_dots == gt.s1_dots && gt2.s_scaled == gt.s_scaled
                &&& gt2.p_f32 == gt.p_f32 && gt2.p_bf16 == gt.p_bf16
                &&& gt2.o_acc == gt.o_acc && (gt2 != gt ==> gt2.o_tile.len()
                    == ctx.geo().o_reg_count())
                &&& gt2.o_norm_f32 == gt.o_norm_f32 && gt2.o_out_bf16 == gt.o_out_bf16
                &&& (!(128 * wg_spc.0 <= t < 128 * wg_spc.0 + 128) ==> gt2 == gt)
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
        post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs && post.events
            == pre.events && post.global_ideal == pre.global_ideal && post.smem == pre.smem
            && post.smem_ideal == pre.smem_ideal && post.smem_last_write == pre.smem_last_write
            && post.smem_last_reads == pre.smem_last_reads && post.smem_tma_sync
            == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            && post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock && post.barrier_phase_vclock == pre.barrier_phase_vclock
            && post.barrier_phase_tma == pre.barrier_phase_tma && post.consumer_cursor
            == pre.consumer_cursor && post.pending_loads == pre.pending_loads && post.pending_stores
            == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group && post.bar_epoch
            == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
            && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history && post.wg_reg_cap == pre.wg_reg_cap,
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
        tc_inv_smem(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
{
    hide(tc_scaled_score);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let n = ctx.n_threads();
    let wg = wg_spc.0;
    let leader = 128 * wg;
    touch(pre.threads[leader + 0]);
    lemma_hopper_past_bar0(ctx, pre, g, leader);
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
            touch(pre.threads[t]);
            touch(g2.th[t]);
            if leader <= t < leader + 128 {
                touch(pre.threads[leader + (t - leader)]);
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
    assert forall|t: int| 0 <= t < n implies ((#[trigger] post.threads[t]).pc
        > ctx.plan.pcs.bar0_pc as nat) == (pre.threads[t].pc > ctx.plan.pcs.bar0_pc as nat) && ((
    post.threads[t].pc > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[t].pc
        > ctx.plan.lp.vt_bar_post_pc as nat)) && ((ctx.plan.lp.vt_start_pc as nat
        <= post.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat) ==> (ctx.plan.lp.vt_start_pc as nat
        <= pre.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)) by {
        if leader <= t < leader + 128 {
            touch(pre.threads[leader + (t - leader)]);
        }
    }
    assert(post.threads[0].pc > ctx.plan.pcs.bar0_pc as nat) by {
        touch(pre.threads[0]);
        touch(post.threads[0]);
    }
    lemma_hopper_vclock_mono_barriers(ctx, pre, post, g);
    assert(g.th.len() == n) by {
        reveal(tc_inv_shapes);
    }
    lemma_barriers_ghost_eq(ctx, post, g, g2);
    lemma_hopper_vclock_mono_smem(ctx, pre, post, g);
    lemma_smem_ghost_eq(ctx, post, g, g2);
    assert(tc_inv_events(ctx, post, g2)) by {
        reveal(tc_inv_events);
    }
}

proof fn lemma_s2_ctrl_threads(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
    spc: nat,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_threads(ctx, pre, g),
        tc_inv_shapes(ctx, pre, g),
        tc_inv_shapes(ctx, post, g),
        0 <= wg < ctx.geo().n_wgs as int,
        ctx.plan.pcs.stage2_pc as nat <= spc < ctx.plan.lp.wgmma_wait_s2_pc as nat,
        post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            && post.packed_regs == pre.packed_regs,
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == spc,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]) == (if 128 * wg <= t < 128
                * wg + 128 {
                spec_with_pc(pre.threads[t], spc + 1)
            } else {
                pre.threads[t]
            }),
    ensures
        tc_inv_threads(ctx, post, g),
{
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(Samples::fold);
    hide(tc_weight_ideal);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let leader = 128 * wg;
    assert(tc_inv_threads(ctx, post, g)) by {
        reveal(tc_inv_threads);
        assert forall|t: int| 0 <= t < ctx.n_threads() implies {
            let upc = (#[trigger] post.threads[t]).pc;
            if upc < ctx.plan.pcs.loop_hdr_pc as nat {
                tc_th_prologue_ok(ctx, post, g, t)
            } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
                tc_th_persist_ok(ctx, post, g, t) && tc_th_loop_ok(ctx, post, g, t)
            } else {
                tc_th_persist_ok(ctx, post, g, t) && tc_th_epi_ok(ctx, post, g, t)
            }
        } by {
            touch(pre.threads[t]);
            if leader <= t < leader + 128 {
                touch(pre.threads[leader + (t - leader)]);
                assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t));
            } else {
                lemma_hopper_th_unchanged(ctx, pre, post, g, g, t);
            }
        }
    }
}

/// Deterministic Stage-2 `WgmmaFence` step at `stage2_pc` on warpgroup `wg`.
pub proof fn lemma_hopper_s2_step_fence(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc
                == ctx.plan.pcs.stage2_pc as nat,
    ensures
        hopper_wg_env(ctx).step_wg(pre, post, wg, ctx.plan.pcs.stage2_pc as nat),
        forall|p2: CtaState| #[trigger]
            hopper_wg_env(ctx).step_wg(pre, p2, wg, ctx.plan.pcs.stage2_pc as nat) ==> p2 == post,
        tc_cta_inv(ctx, post, g),
        tc_wgmma_local_inv(ctx, post, g),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_hopper_vt_ok);
    hide(tc_hopper_global_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_extract_s2_valid(ctx);
    let spc = ctx.plan.pcs.stage2_pc as nat;
    let leader = 128 * wg;
    lemma_wg_same_iter(ctx, pre, g, wg, spc);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()) by {
        reveal(tc_inv_shapes);
    }
    let post = lemma_wg_step_fence(hopper_wg_env(ctx), pre, wg, spc);
    lemma_s2_wg_cta_frame(ctx, pre, post, g, g, (wg, spc));
    assert(tc_inv_pending(ctx, post, g)) by {
        reveal(tc_inv_pending);
    }
    lemma_s2_ctrl_threads(ctx, pre, post, g, wg, spc);
    assert(tc_wgmma_local_inv(ctx, post, g)) by {
        reveal(tc_wgmma_local_inv);
        lemma_hopper_wg_global_vt_frame(ctx, pre, post, g, g, (wg, spc));
        assert forall|wg2: int|
            0 <= wg2 < ctx.geo().n_wgs as int implies #[trigger] tc_hopper_wg_ok(
            ctx,
            post,
            g,
            wg2,
        ) by {
            if wg2 == wg {
                assert(tc_hopper_wg_ok(ctx, pre, g, wg));
                let wgc = tc_wgmma_ops_per_iter(ctx.geo());
                let iter = g.th[leader].iter;
                let sub0 = tc_wg_sub_epoch(ctx, spc);
                let sub1 = tc_wg_sub_epoch(ctx, spc + 1);
                assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int))
                    by (nonlinear_arith);
                lemma_mod_multiples_vanish(iter as int, sub0 as int, wgc as int);
                lemma_mod_multiples_vanish(iter as int, sub1 as int, wgc as int);
                lemma_small_mod(sub0, wgc);
                lemma_small_mod(sub1, wgc);
                touch(pre.threads[leader + 0]);
                touch(post.threads[leader + 0]);
                assert forall|lt: int|
                    #![trigger post.threads[leader + lt]]
                    0 <= lt < 128 implies tc_wg_epoch_of(
                    ctx,
                    g.th[leader + lt].iter,
                    post.threads[leader + lt].pc,
                ) == tc_wg_epoch_of(ctx, iter, spc + 1) && tc_hopper_s2_entry_ok(
                    ctx,
                    post,
                    g,
                    leader + lt,
                ) by {
                    touch(pre.threads[leader + lt]);
                    touch(pre.wg_branch_history[leader + lt]);
                    assert forall|u: int| leader <= u < leader + 128 implies (
                    #[trigger] post.threads[u]).f == pre.threads[u].f && post.ideal_regs[u]
                        == pre.ideal_regs[u] && ctx.plan.pcs.stage2_pc as nat <= post.threads[u].pc
                        < ctx.plan.pcs.advance_pc as nat && ctx.plan.pcs.stage2_pc as nat
                        <= pre.threads[u].pc < ctx.plan.pcs.advance_pc as nat by {
                        touch(pre.threads[leader + (u - leader)]);
                    }
                    lemma_s2_entry_pc_step(ctx, pre, post, g, wg, lt);
                }
            } else {
                lemma_hopper_wg_other_preserved(ctx, pre, post, g, g, wg2);
            }
        }
    }
    post
}

/// Deterministic Stage-2 `WgmmaCommitGroup` step at `stage2_pc + 8` on warpgroup `wg`.
pub proof fn lemma_hopper_s2_step_commit(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == (
            ctx.plan.pcs.stage2_pc as int + 8) as nat,
    ensures
        hopper_wg_env(ctx).step_wg(pre, post, wg, (ctx.plan.pcs.stage2_pc as int + 8) as nat),
        forall|p2: CtaState| #[trigger]
            hopper_wg_env(ctx).step_wg(pre, p2, wg, (ctx.plan.pcs.stage2_pc as int + 8) as nat)
                ==> p2 == post,
        tc_cta_inv(ctx, post, g),
        tc_wgmma_local_inv(ctx, post, g),
{
    hide(tc_hopper_s2_pending_ok);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_hopper_vt_ok);
    hide(tc_hopper_global_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_extract_s2_valid(ctx);
    let spc = (ctx.plan.pcs.stage2_pc as int + 8) as nat;
    let leader = 128 * wg;
    lemma_wg_same_iter(ctx, pre, g, wg, spc);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()) by {
        reveal(tc_inv_shapes);
    }
    let post = lemma_wg_step_commit(hopper_wg_env(ctx), pre, wg, spc);
    lemma_s2_wg_cta_frame(ctx, pre, post, g, g, (wg, spc));
    assert(tc_inv_pending(ctx, post, g)) by {
        reveal(tc_inv_pending);
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
            ctx,
            g,
            #[trigger] post.pending_wgmmas[pi],
        ) by {
            let p0 = pre.pending_wgmmas[pi];
            let pw = post.pending_wgmmas[pi];
            assert(tc_pending_wgmma_ok(ctx, g, p0));
            if p0.warpgroup == wg as nat && p0.group_id is None {
                assert(pw.d_reg_ids == p0.d_reg_ids && pw.a_reg_ids == p0.a_reg_ids && pw.smem_rows
                    == p0.smem_rows && pw.result_words == p0.result_words && pw.result_ideals
                    == p0.result_ideals);
                if p0.d_reg_ids == regf32_seq_set(ctx.plan.lp.s_regs@) {
                    let cs = choose|cs: nat|
                        cs < ctx.geo().stages && g.slots[cs as int] is Readable && (forall|r: int|
                         #[trigger]
                            p0.smem_rows.contains(r) ==> (ctx.q_wg_smem_base(wg) <= r && r + 16
                                <= ctx.q_wg_smem_base(wg) + (ctx.geo().q_wg_bytes as int)) || (
                            ctx.k_slot_addr(cs, 0) <= r && r + 16 <= ctx.k_slot_addr(cs, 0) + (
                            ctx.geo().kv_tile_bytes as int)));
                    assert(cs < ctx.geo().stages && g.slots[cs as int] is Readable);
                }
            }
        }
    }
    lemma_s2_ctrl_threads(ctx, pre, post, g, wg, spc);
    assert(tc_wgmma_local_inv(ctx, post, g)) by {
        reveal(tc_wgmma_local_inv);
        lemma_hopper_wg_global_vt_frame(ctx, pre, post, g, g, (wg, spc));
        assert forall|wg2: int|
            0 <= wg2 < ctx.geo().n_wgs as int implies #[trigger] tc_hopper_wg_ok(
            ctx,
            post,
            g,
            wg2,
        ) by {
            if wg2 == wg {
                assert(tc_hopper_wg_ok(ctx, pre, g, wg));
                let wgc = tc_wgmma_ops_per_iter(ctx.geo());
                let iter = g.th[leader].iter;
                let sub0 = tc_wg_sub_epoch(ctx, spc);
                let sub1 = tc_wg_sub_epoch(ctx, spc + 1);
                assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int))
                    by (nonlinear_arith);
                lemma_mod_multiples_vanish(iter as int, sub0 as int, wgc as int);
                lemma_mod_multiples_vanish(iter as int, sub1 as int, wgc as int);
                lemma_small_mod(sub0, wgc);
                lemma_small_mod(sub1, wgc);
                lemma_wg_pending_commit(
                    pre.pending_wgmmas,
                    wg as nat,
                    pre.next_wgmma_group[wg],
                    wg as nat,
                );
                assert(tc_hopper_s2_pending_ok(ctx, pre, g, wg, 4, false)) by {
                    touch(pre.threads[leader + 0]);
                }
                let w0 = wg_pending(pre.pending_wgmmas, wg as nat);
                let w1 = wg_pending(post.pending_wgmmas, wg as nat);
                assert(w1.len() == 4 && post.next_wgmma_group[wg] == pre.next_wgmma_group[wg] + 1)
                    by {
                    reveal(tc_hopper_s2_pending_ok);
                }
                assert forall|pi: int| 0 <= pi < 4 implies (#[trigger] w1[pi]) == (PendingWgmma {
                    group_id: Some(pre.next_wgmma_group[wg]),
                    ..w0[pi]
                }) by {
                    reveal(tc_hopper_s2_pending_ok);
                    touch(w0[pi]);
                }
                lemma_s2_pending_frame(ctx, pre, post, g, g, (wg, 4, false, true));
                touch(pre.threads[leader + 0]);
                touch(post.threads[leader + 0]);
                assert forall|lt: int|
                    #![trigger post.threads[leader + lt]]
                    0 <= lt < 128 implies tc_wg_epoch_of(
                    ctx,
                    g.th[leader + lt].iter,
                    post.threads[leader + lt].pc,
                ) == tc_wg_epoch_of(ctx, iter, spc + 1) && tc_hopper_s2_entry_ok(
                    ctx,
                    post,
                    g,
                    leader + lt,
                ) by {
                    touch(pre.threads[leader + lt]);
                    touch(pre.wg_branch_history[leader + lt]);
                    assert forall|u: int| leader <= u < leader + 128 implies (
                    #[trigger] post.threads[u]).f == pre.threads[u].f && post.ideal_regs[u]
                        == pre.ideal_regs[u] && ctx.plan.pcs.stage2_pc as nat <= post.threads[u].pc
                        < ctx.plan.pcs.advance_pc as nat && ctx.plan.pcs.stage2_pc as nat
                        <= pre.threads[u].pc < ctx.plan.pcs.advance_pc as nat by {
                        touch(pre.threads[leader + (u - leader)]);
                    }
                    lemma_s2_entry_pc_step(ctx, pre, post, g, wg, lt);
                }
            } else {
                lemma_wg_pending_commit(
                    pre.pending_wgmmas,
                    wg as nat,
                    pre.next_wgmma_group[wg],
                    wg2 as nat,
                );
                lemma_hopper_wg_other_preserved(ctx, pre, post, g, g, wg2);
            }
        }
    }
    post
}

} // verus!
