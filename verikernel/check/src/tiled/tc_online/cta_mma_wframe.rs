//! Warp-collective CTA invariant and Blackwell phase-local invariant frame
//! lemmas for `LdMatrixX4B16` and `MmaSyncBf16M16N8K16` steps.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_frame::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
pub use super::cta_mma_wframe_aux::*;
pub use super::cta_mma_wframe_ld::*;
use super::cta_mma_wframe_smem::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// The instruction leaves the other warps' registers and ghost state intact.
pub open spec fn mma_warp_others_unchanged(f: MmaWarpFrame) -> bool {
    forall|u: int|
        0 <= u < 128 && !(32 * f.gw <= u < 32 * f.gw + 32) ==> (#[trigger] f.post.threads[u])
            == f.pre.threads[u] && f.post.ideal_regs[u] == f.pre.ideal_regs[u]
            && f.post.packed_regs[u] == f.pre.packed_regs[u] && f.g2.th[u] == f.g.th[u]
}

/// Isolated `tc_inv_shapes` preservation across a Blackwell warp step.
proof fn lemma_mma_warp_shapes_ok(ctx: TcCtaCtx, f: MmaWarpFrame)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, f.pre, f.g),
        cta_state_shapes(f.post, 128),
        0 <= f.gw < 4,
        mma_in_s1(ctx.plan.pcs, f.pc) || (mma_in_s2(ctx.plan.pcs, f.pc) && f.pc
            < ctx.plan.pcs.arrive_ce_pc as nat),
        f.g2.q_phase == f.g.q_phase && f.g2.slots == f.g.slots && f.g2.vt == f.g.vt && f.g2.epi
            == f.g.epi && f.g2.row_scores == f.g.row_scores && f.g2.th.len() == 128,
        f.post.bar_epoch == f.pre.bar_epoch && f.post.block_branch_history
            == f.pre.block_branch_history && f.post.warp_branch_history == f.pre.warp_branch_history
            && f.post.wg_branch_history == f.pre.wg_branch_history && f.post.wg_reg_cap
            == f.pre.wg_reg_cap,
        forall|u: int|
            0 <= u < 128 && !(32 * f.gw <= u < 32 * f.gw + 32) ==> (#[trigger] f.post.threads[u])
                == f.pre.threads[u] && f.g2.th[u] == f.g.th[u],
        forall|lane: int|
            0 <= lane < 32 ==> {
                let th0 = f.pre.threads[32 * f.gw + lane];
                let th1 = #[trigger] f.post.threads[32 * f.gw + lane];
                let gt0 = f.g.th[32 * f.gw + lane];
                let gt1 = f.g2.th[32 * f.gw + lane];
                &&& th0.pc == f.pc && th1.pc == f.pc + 1
                &&& spec_state_well_formed(th1) && spec_same_register_shape(th0, th1) && th1.mem
                    == th0.mem
                &&& gt1.iter == gt0.iter && gt1.slot_laps == gt0.slot_laps && gt1.empty_laps
                    == gt0.empty_laps
                &&& gt1.s1_dots.len() == 16 && gt1.s_scaled == gt0.s_scaled
                &&& gt1.p_f32 == gt0.p_f32 && gt1.p_bf16 == gt0.p_bf16
                &&& gt1.o_acc == gt0.o_acc && gt1.o_tile.len() == ctx.geo().o_reg_count()
                &&& gt1.o_norm_f32 == gt0.o_norm_f32 && gt1.o_out_bf16 == gt0.o_out_bf16
            },
    ensures
        tc_inv_shapes(ctx, f.post, f.g2),
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    let leader = 32 * f.gw;
    assert forall|u: int| 0 <= u < 128 implies {
        let th = #[trigger] f.post.threads[u];
        let gt = f.g2.th[u];
        &&& th.pc < ctx.lines().len() && spec_state_well_formed(th) && spec_state_reg_counts_match(
            th,
            &ctx.p,
        )
        &&& gt.iter <= ctx.num_iters()
        &&& gt.slot_laps.len() == ctx.geo().stages as nat && gt.empty_laps.len()
            == ctx.geo().stages as nat
        &&& gt.s1_dots.len() == 16 && gt.s_scaled.len() == 16 && gt.p_f32.len() == 16
            && gt.p_bf16.len() == 16
        &&& gt.o_acc.len() == ctx.geo().o_reg_count() && gt.o_tile.len() == ctx.geo().o_reg_count()
        &&& gt.o_norm_f32.len() == ctx.geo().o_reg_count() && gt.o_out_bf16.len()
            == ctx.geo().o_reg_count()
        &&& f.post.bar_epoch[u] == tc_bar_epoch_of(ctx, gt.iter, th.pc)
        &&& f.post.block_branch_history[u] == tc_hist_of(
            ctx,
            gt.iter,
            th.pc,
            CollectiveScope::Block,
        )
        &&& f.post.warp_branch_history[u] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warp)
        &&& f.post.wg_branch_history[u] == tc_hist_of(
            ctx,
            gt.iter,
            th.pc,
            CollectiveScope::Warpgroup,
        )
        &&& (u > 0 ==> th.mem == ctx.mem)
        &&& (u == 0 && (forall|ti: int|
            0 <= ti < (ctx.geo().n_wgs * ctx.geo().d_halves) as int
                ==> !#[trigger] f.g2.epi.store_retired[ti]) ==> th.mem == ctx.mem)
    } by {
        assert(f.pre.threads[u].pc < ctx.lines().len());
        if leader <= u < leader + 32 {
            assert(f.post.threads[32 * f.gw + (u - leader)] == f.post.threads[u]);
        }
    }
}

/// Preserve clauses 1..5, outside-warp `tc_inv_threads`, and `mma_global_inv` for a warp step.
pub proof fn lemma_mma_warp_base_and_global(ctx: TcCtaCtx, f: MmaWarpFrame)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, f.pre, f.g),
        tc_mma_local_inv(ctx, f.pre, f.g),
        cta_state_shapes(f.post, 128),
        0 <= f.gw < 4,
        mma_in_s1(ctx.plan.pcs, f.pc) || (mma_in_s2(ctx.plan.pcs, f.pc) && f.pc
            < ctx.plan.pcs.arrive_ce_pc as nat),
        f.g2.q_phase == f.g.q_phase && f.g2.slots == f.g.slots && f.g2.vt == f.g.vt && f.g2.epi
            == f.g.epi && f.g2.row_scores == f.g.row_scores && f.g2.th.len() == 128,
        mma_warp_others_unchanged(f),
        forall|lane: int|
            0 <= lane < 32 ==> {
                let th0 = f.pre.threads[32 * f.gw + lane];
                let th1 = #[trigger] f.post.threads[32 * f.gw + lane];
                let gt0 = f.g.th[32 * f.gw + lane];
                let gt1 = f.g2.th[32 * f.gw + lane];
                &&& th0.pc == f.pc && th1.pc == f.pc + 1
                &&& spec_state_well_formed(th1) && spec_same_register_shape(th0, th1) && th1.mem
                    == th0.mem
                &&& gt1.iter == gt0.iter && gt1.q_waited == gt0.q_waited
                &&& gt1.slot_laps == gt0.slot_laps && gt1.empty_laps == gt0.empty_laps
                &&& gt1.s1_dots.len() == 16 && gt1.s_scaled == gt0.s_scaled
                &&& gt1.p_f32 == gt0.p_f32 && gt1.p_bf16 == gt0.p_bf16
                &&& gt1.o_acc == gt0.o_acc && gt1.o_tile.len() == ctx.geo().o_reg_count()
                &&& gt1.o_norm_f32 == gt0.o_norm_f32 && gt1.o_out_bf16 == gt0.o_out_bf16
            },
        f.post.events == f.pre.events && f.post.global_ideal == f.pre.global_ideal && f.post.smem
            == f.pre.smem && f.post.smem_ideal == f.pre.smem_ideal && f.post.smem_last_write
            == f.pre.smem_last_write && f.post.smem_tma_sync == f.pre.smem_tma_sync
            && f.post.smem_unpublished_generic == f.pre.smem_unpublished_generic && f.post.barriers
            == f.pre.barriers && f.post.barrier_init_owner == f.pre.barrier_init_owner
            && f.post.barrier_released == f.pre.barrier_released && f.post.barrier_release_clock
            == f.pre.barrier_release_clock && f.post.barrier_phase_vclock
            == f.pre.barrier_phase_vclock && f.post.barrier_phase_tma == f.pre.barrier_phase_tma
            && f.post.consumer_cursor == f.pre.consumer_cursor && f.post.pending_loads
            == f.pre.pending_loads && f.post.pending_stores == f.pre.pending_stores
            && f.post.next_bulk_group == f.pre.next_bulk_group && f.post.pending_wgmmas
            == f.pre.pending_wgmmas && f.post.bar_epoch == f.pre.bar_epoch
            && f.post.block_branch_history == f.pre.block_branch_history
            && f.post.warp_branch_history == f.pre.warp_branch_history && f.post.wg_branch_history
            == f.pre.wg_branch_history && f.post.wg_reg_cap == f.pre.wg_reg_cap,
        ({
            let leader = 32 * f.gw;
            let vc_w = vclock_join_range(f.pre.vclock, leader, leader + 32, 128);
            let acq_w = tma_acq_join_range(f.pre.tma_acquired, leader, leader + 32);
            let clk_w = vc_w[leader] + 1;
            let vc_after = vc_w.update(leader, clk_w);
            let cs = tc_c_slot(ctx.geo().stages as nat, f.g.th[leader].iter);
            &&& f.post.vclock == Seq::new(
                128,
                |t: int|
                    if leader <= t < leader + 32 {
                        vc_after
                    } else {
                        f.pre.vclock[t]
                    },
            )
            &&& f.post.tma_acquired == Seq::new(
                128,
                |t: int|
                    if leader <= t < leader + 32 {
                        acq_w
                    } else {
                        f.pre.tma_acquired[t]
                    },
            )
            &&& match f.read_rows {
                None => f.post.smem_last_reads == f.pre.smem_last_reads,
                Some(rows) => {
                    &&& f.post.smem_last_reads == record_smem_reads_rows(
                        f.pre.smem_last_reads,
                        rows,
                        leader as nat,
                        clk_w,
                    )
                    &&& (forall|r: int| #[trigger]
                        rows.contains(r) ==> if f.read_in_q {
                            ctx.arena_base() <= r && r + 16 <= ctx.arena_base() + (
                            ctx.geo().q_bytes as int)
                        } else {
                            ctx.k_slot_addr(cs, 0) <= r && r + 16 <= ctx.k_slot_addr(cs, 0) + 2 * (
                            ctx.geo().kv_tile_bytes as int)
                        })
                },
            }
        }),
    ensures
        tc_inv_shapes(ctx, f.post, f.g2),
        tc_inv_barriers(ctx, f.post, f.g2),
        tc_inv_smem(ctx, f.post, f.g2),
        tc_inv_pending(ctx, f.post, f.g2),
        tc_inv_events(ctx, f.post, f.g2),
        mma_global_inv(ctx, f.post, f.g2),
        forall|u: int|
            0 <= u < 128 && !(32 * f.gw <= u < 32 * f.gw + 32) ==> {
                let pc = (#[trigger] f.post.threads[u]).pc;
                let pcs = ctx.plan.pcs;
                &&& (if pc < pcs.loop_hdr_pc as nat {
                    tc_th_prologue_ok(ctx, f.post, f.g2, u)
                } else if pc < pcs.loop_exit_pc as nat {
                    tc_th_persist_ok(ctx, f.post, f.g2, u) && tc_th_loop_ok(ctx, f.post, f.g2, u)
                } else {
                    tc_th_persist_ok(ctx, f.post, f.g2, u) && tc_th_epi_ok(ctx, f.post, f.g2, u)
                })
                &&& (pcs.stage1_pc as nat <= pc && pc <= pcs.after_s1_pc as nat ==> mma_th_s1_inv(
                    ctx,
                    f.post,
                    f.g2,
                    u,
                ))
                &&& (pcs.stage2_pc as nat <= pc && pc <= pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(
                    ctx,
                    f.post,
                    f.g2,
                    u,
                ))
            },
{
    hide(tc_th_prologue_ok);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_mma_ctx_facts(ctx);
    let leader = 32 * f.gw;
    let pcs = ctx.plan.pcs;
    let geo = ctx.geo();
    assert(cta_state_shapes(f.pre, 128) && f.g.th.len() == 128 && f.g.slots.len()
        == geo.stages as nat && (forall|t: int|
        0 <= t < 128 ==> (#[trigger] f.pre.threads[t]).pc < ctx.lines().len())) by {
        reveal(tc_inv_shapes);
    }
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] f.pre.threads[32 * f.gw + lane]).pc
        == f.pc && f.post.threads[32 * f.gw + lane].pc == f.pc + 1 by {
        assert(f.post.threads[32 * f.gw + lane].pc == f.pc + 1);
    }
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] f.g2.th[32 * f.gw + lane]).q_waited
        == f.g.th[32 * f.gw + lane].q_waited && f.g2.th[32 * f.gw + lane].slot_laps == f.g.th[32
        * f.gw + lane].slot_laps && f.g2.th[32 * f.gw + lane].empty_laps == f.g.th[32 * f.gw
        + lane].empty_laps by {
        assert(f.post.threads[32 * f.gw + lane].pc == f.pc + 1);
    }
    assert(f.pre.threads[32 * f.gw].pc == f.pc) by {
        assert(f.post.threads[32 * f.gw + 0].pc == f.pc + 1);
    }
    lemma_mma_warp_converged_iter(ctx, f.pre, f.g, f.gw);
    lemma_mma_warp_shapes_ok(ctx, f);
    lemma_mma_warp_barriers_ok(ctx, f);
    let cs = tc_c_slot(geo.stages as nat, f.g.th[leader].iter);
    assert(f.g.slots[cs as int] is Readable && !f.g.slots[cs as int]->Readable_arrived[leader]) by {
        reveal(tc_inv_threads);
        reveal(tc_th_loop_ok);
        assert(tc_th_loop_ok(ctx, f.pre, f.g, leader));
    }
    assert(f.g.q_phase is Ready) by {
        reveal(tc_mma_local_inv);
        reveal(mma_global_inv);
        assert(pcs.loop_hdr_pc as nat <= f.pre.threads[leader].pc && f.pre.threads[leader].pc
            <= pcs.epi_bar0_pc as nat);
    }
    lemma_mma_warp_smem_ok(ctx, f);
    assert(tc_inv_pending(ctx, f.post, f.g2)) by {
        reveal(tc_inv_pending);
    }
    assert(tc_inv_events(ctx, f.post, f.g2)) by {
        reveal(tc_inv_events);
    }
    assert(mma_global_inv(ctx, f.post, f.g2)) by {
        reveal(tc_mma_local_inv);
        reveal(mma_global_inv);
        assert(f.pre.threads[leader].pc > pcs.bar0_pc as nat);
        assert(f.pre.threads[0].pc > (pcs.bar0_pc - 2) as nat);
        if f.gw == 0 {
            assert(f.post.threads[32 * f.gw + 0].pc == f.pc + 1);
        } else {
            assert(f.post.threads[0] == f.pre.threads[0]);
        }
        assert(f.post.threads[0].pc > (pcs.bar0_pc - 2) as nat);
        assert forall|k: (int, nat)| #[trigger]
            f.post.barrier_phase_vclock.dom().contains(
                k,
            ) implies f.post.barrier_phase_vclock[k].len() == 128 by {
            assert(f.pre.barrier_phase_vclock.dom().contains(k));
        }
        assert forall|gw2: int, lane: int|
            0 <= gw2 < 4 && 0 <= lane < 32 implies mma_effective_iter(
            pcs,
            f.g2.th[32 * gw2 + lane].iter,
            (#[trigger] f.post.threads[32 * gw2 + lane]).pc,
        ) == mma_effective_iter(pcs, f.g2.th[32 * gw2].iter, f.post.threads[32 * gw2].pc) by {
            assert(f.pre.threads[32 * gw2 + lane].pc < ctx.lines().len());
            assert(f.pre.threads[32 * gw2].pc < ctx.lines().len());
            if gw2 == f.gw {
                assert(f.post.threads[32 * f.gw + lane].pc == f.pc + 1);
                assert(f.post.threads[32 * f.gw + 0].pc == f.pc + 1);
            }
        }
    }
    assert forall|u: int| 0 <= u < 128 && !(leader <= u < leader + 32) implies {
        let pc = (#[trigger] f.post.threads[u]).pc;
        &&& (if pc < pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, f.post, f.g2, u)
        } else if pc < pcs.loop_exit_pc as nat {
            tc_th_persist_ok(ctx, f.post, f.g2, u) && tc_th_loop_ok(ctx, f.post, f.g2, u)
        } else {
            tc_th_persist_ok(ctx, f.post, f.g2, u) && tc_th_epi_ok(ctx, f.post, f.g2, u)
        })
        &&& (pcs.stage1_pc as nat <= pc && pc <= pcs.after_s1_pc as nat ==> mma_th_s1_inv(
            ctx,
            f.post,
            f.g2,
            u,
        ))
        &&& (pcs.stage2_pc as nat <= pc && pc <= pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(
            ctx,
            f.post,
            f.g2,
            u,
        ))
    } by {
        reveal(tc_mma_local_inv);
        assert(f.pre.threads[u].pc < ctx.lines().len());
        lemma_tc_th_unchanged(ctx, f.pre, f.post, f.g, f.g2, u);
        let pc = f.post.threads[u].pc;
        if pcs.stage1_pc as nat <= pc && pc <= pcs.after_s1_pc as nat {
            assert(mma_th_s1_inv(ctx, f.pre, f.g, u));
            lemma_mma_th_s1_inv_frame(ctx, f.pre, f.post, f.g, f.g2, u);
        }
        if pcs.stage2_pc as nat <= pc && pc <= pcs.arrive_ce_pc as nat {
            assert(mma_th_s2_inv(ctx, f.pre, f.g, u));
            assert(match f.g2.slots[tc_c_slot(geo.stages as nat, f.g2.th[u].iter) as int] {
                TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == f.g2.th[u].iter
                    && !arrived[u],
                _ => false,
            }) by {
                reveal(mma_th_s2_inv);
                reveal(mma_s2_entry_ok);
            }
            assert forall|k: int| 0 <= k < 4 implies {
                (pcs.stage2_pc as nat <= (#[trigger] f.post.threads[4 * (u / 4) + k]).pc
                    && f.post.threads[4 * (u / 4) + k].pc <= pcs.arrive_ce_pc as nat && f.g2.th[4
                    * (u / 4) + k].iter == f.g2.th[u].iter) ==> f.g2.th[4 * (u / 4)
                    + k].o_tile[0].p_bf16 == f.g2.th[u].o_tile[0].p_bf16 && f.g2.th[4 * (u / 4)
                    + k].o_tile[2].p_bf16 == f.g2.th[u].o_tile[2].p_bf16 && f.g2.th[4 * (u / 4)
                    + k].o_tile[0].m_new_ideal == f.g2.th[u].o_tile[0].m_new_ideal && f.g2.th[4 * (u
                    / 4) + k].o_tile[2].m_new_ideal == f.g2.th[u].o_tile[2].m_new_ideal
            } by {
                reveal(mma_th_s2_inv);
                reveal(mma_s2_entry_ok);
                assert(!(leader <= 4 * (u / 4) + k < leader + 32));
                assert(f.pre.threads[4 * (u / 4) + k].pc < ctx.lines().len());
            }
            lemma_mma_th_s2_inv_frame(ctx, f.pre, f.post, f.g, f.g2, u);
        }
    }
}

} // verus!
