//! Hopper (`TcBackend::Wgmma`) Stage-2 retirement (`wgmma_wait_s2_pc == stage2_pc + 9`)
//! soundness proof: retires `o_regs`, advances `o_acc` via `lemma_tc_online_tile_step`,
//! updates `V_T` read clocks, and re-establishes `V_T` writability for `n_wgs == 1`.
use super::cta_ctx::*;
use super::cta_drain_matrix_effect::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_rescaling_aux::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_s1_ctrl::*;
use super::cta_wgmma_s2_effect::*;
use super::cta_wgmma_s2_retire::*;
use super::cta_wgmma_s2_sync::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_smem_tiles::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use super::types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Next running online accumulator state for thread `t` element `oi` after Stage-2 retirement.
pub open spec fn s2_next_acc(ctx: TcCtaCtx, g: TcCtaGhost, t: int, oi: int) -> TcOnlineAccState {
    let acc = g.th[t].o_acc[oi];
    let tile = g.th[t].o_tile[oi];
    let row = tc_o_row(ctx, t, oi);
    let q_cta = ctx.q_cta_row0();
    TcOnlineAccState {
        t: acc.t + 1,
        k_done: tile.hi,
        m_word: tile.m_new,
        m_ideal: tile.m_new_ideal,
        num_word: tile.num_words[4] as int,
        mass_word: tile.mass_next,
        mass_ge_one: (acc.mass_ge_one && Storage::F32.decode(acc.m_word) == Storage::F32.decode(
            tile.m_new,
        )) || exists|j: int|
            tile.lo <= j < tile.hi && j <= row && Storage::F32.decode(
                #[trigger] g.row_scores[row - q_cta][j],
            ) == Storage::F32.decode(tile.m_new),
    }
}

pub open spec fn s2_wait_ghost(ctx: TcCtaCtx, g: TcCtaGhost, wg: int) -> TcCtaGhost {
    let leader = 128 * wg;
    let o_len = ctx.geo().o_reg_count() as int;
    let n = ctx.n_threads();
    TcCtaGhost {
        th: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    TcThreadGhost {
                        o_acc: Seq::new(o_len as nat, |oi: int| s2_next_acc(ctx, g, t, oi)),
                        ..g.th[t]
                    }
                } else {
                    g.th[t]
                },
        ),
        ..g
    }
}

/// Isolated `tc_inv_smem` preservation for `wgmma_wait_s2_pc` (`record_smem_reads_rows` on `V_T`).
proof fn lemma_wait_s2_smem_ok(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, wg: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_smem(ctx, pre, g),
        g.vt.ready,
        g.q_phase is Ready,
        cta_state_shapes(post, ctx.n_threads()),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc
                == ctx.plan.lp.wgmma_wait_s2_pc as nat,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]).pc == (if 128 * wg <= t < 128
                * wg + 128 {
                ctx.plan.pcs.advance_pc as nat
            } else {
                pre.threads[t].pc
            }),
        ({
            let leader = 128 * wg;
            let rr = retired_wgmma_rows(pre.pending_wgmmas, wg, pre.next_wgmma_group[wg]);
            let clk_wg = post.vclock[leader][leader];
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write && post.smem_tma_sync
                == pre.smem_tma_sync
            &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
            &&& post.pending_loads == pre.pending_loads && post.barriers == pre.barriers
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock
            &&& post.smem_last_reads == record_smem_reads_rows(
                pre.smem_last_reads,
                rr,
                leader as nat,
                clk_wg,
            )
            &&& (forall|r: int| #[trigger]
                rr.contains(r) ==> ctx.vt_base() <= r && r + 16 <= ctx.vt_base() + (
                ctx.geo().feat_dim as int) * 128)
        }),
        forall|t: int, u: int|
            0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u]
                >= pre.vclock[t][u],
        forall|t: int, mb: int|
            0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
    ensures
        tc_inv_smem(ctx, post, g),
{
    hide(tc_swz_half_addr);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let leader = 128 * wg;
    let rr = retired_wgmma_rows(pre.pending_wgmmas, wg, pre.next_wgmma_group[wg]);
    let mid = CtaState { smem_last_reads: pre.smem_last_reads, ..post };
    assert(cta_state_shapes(mid, n) && (forall|t: int|
        0 <= t < n ==> ((#[trigger] mid.threads[t]).pc > ctx.plan.lp.vt_bar_post_pc as nat) == (
        pre.threads[t].pc > ctx.plan.lp.vt_bar_post_pc as nat) && ((ctx.plan.lp.vt_start_pc as nat
            <= mid.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat) ==> (
        ctx.plan.lp.vt_start_pc as nat <= pre.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat))))
        by {
        reveal(tc_inv_shapes);
        assert forall|t: int| 0 <= t < n implies ((#[trigger] mid.threads[t]).pc
            > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[t].pc
            > ctx.plan.lp.vt_bar_post_pc as nat) by {
            if leader <= t < leader + 128 {
                touch(pre.threads[leader + (t - leader)]);
            }
        }
    }
    lemma_hopper_vclock_mono_smem(ctx, pre, mid, g);
    assert forall|a: int|
        !(ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int)
            * 128) implies #[trigger] post.smem_last_reads.get(a) == mid.smem_last_reads.get(a) by {
        if byte_in_rows16(rr, a) {
            let r = choose|r: int| rr.contains(r) && r <= a < r + 16;
            assert(rr.contains(r));
        }
    }
    lemma_smem_parts(ctx, mid, g);
    lemma_smem_parts(ctx, post, g);
    lemma_vt_input_tiles(ctx, mid, post, g);
    reveal(spec_smem_write_observed);
    assert forall|d: int, j: int|
        #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
        0 <= d < geo.feat_dim as int && 0 <= j < 64 implies hopper_vt_cell(ctx, post, g, d, j) by {
        assert(hopper_vt_cell(ctx, mid, g, d, j));
    }
}

/// Deterministic Stage-2 `WgmmaWaitGroup(0)` step at `wgmma_wait_s2_pc` on warpgroup `wg`.
pub proof fn lemma_hopper_s2_step_wait0(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc
                == ctx.plan.lp.wgmma_wait_s2_pc as nat,
    ensures
        tc_product(ctx, g, res.1, (128 * wg, 128), true),
        res.1.vt == g.vt && res.1.slots == g.slots,
        forall|u: int| 0 <= u < ctx.n_threads() ==> (#[trigger] res.1.th[u]).iter == g.th[u].iter,
        hopper_wg_env(ctx).step_wg(pre, res.0, wg, ctx.plan.lp.wgmma_wait_s2_pc as nat),
        forall|p2: CtaState| #[trigger]
            hopper_wg_env(ctx).step_wg(pre, p2, wg, ctx.plan.lp.wgmma_wait_s2_pc as nat) ==> p2
                == res.0,
        tc_cta_inv(ctx, res.0, res.1),
        tc_wgmma_local_inv(ctx, res.0, res.1),
{
    hide(tc_o_row);
    hide(tc_o_col);
    hide(TcCtaCtx::row_vecs);
    hide(Samples::fold);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(s2_next_acc);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_extract_s2_valid(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.lp.wgmma_wait_s2_pc as nat;
    let leader = 128 * wg;
    let o_len = geo.o_reg_count() as int;
    let d_set = regf32_seq_set(ctx.plan.regs.o_regs@);
    let wgc = tc_wgmma_ops_per_iter(geo);
    lemma_wg_same_iter(ctx, pre, g, wg, pc);
    assert(cta_state_shapes(pre, n) && g.th.len() == n) by {
        reveal(tc_inv_shapes);
    }
    let post = lemma_wg_step_wait0(hopper_wg_env(ctx), pre, wg, pc);
    let cutoff = pre.next_wgmma_group[wg];
    let iter = g.th[leader].iter;
    lemma_s2_retire_effect(ctx, pre, g, wg);
    let g2 = s2_wait_ghost(ctx, g, wg);
    assert(tc_product(ctx, g, g2, (128 * wg, 128), true)) by {
        reveal(s2_next_acc);
        reveal(tile_score_hit);
    }
    lemma_wg_pending_retire(pre.pending_wgmmas, wg as nat, cutoff, wg as nat);
    let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
    touch(wgp[3]);
    lemma_s2_wait_shapes(ctx, pre, post, g, wg);
    touch(pre.threads[leader + 0]);
    assert(g.q_phase is Ready) by {
        reveal(tc_inv_threads);
        reveal(tc_wgmma_local_inv);
        assert(tc_th_persist_ok(ctx, pre, g, leader));
        assert(g.th[leader].q_waited);
    }
    lemma_hopper_past_bar0(ctx, pre, g, leader);
    assert(post.threads[0].pc > ctx.plan.pcs.bar0_pc as nat) by {
        touch(pre.threads[0]);
    }
    assert forall|t: int| 0 <= t < n implies ((#[trigger] post.threads[t]).pc
        > ctx.plan.pcs.bar0_pc as nat) == (pre.threads[t].pc > ctx.plan.pcs.bar0_pc as nat) by {
        if leader <= t < leader + 128 {
            touch(pre.threads[leader + (t - leader)]);
        }
    }
    lemma_hopper_vclock_mono_barriers(ctx, pre, post, g);
    lemma_barriers_ghost_eq(ctx, post, g, g2);
    let rr = retired_wgmma_rows(pre.pending_wgmmas, wg, cutoff);
    assert forall|r: int| #[trigger] rr.contains(r) implies ctx.vt_base() <= r && r + 16
        <= ctx.vt_base() + (geo.feat_dim as int) * 128 by {
        let k = choose|k: int| 0 <= k < wgp.len() && (#[trigger] wgp[k]).smem_rows.contains(r);
        touch(wgp[k]);
    }
    touch(post.vclock[leader + 0]);
    lemma_wait_s2_smem_ok(ctx, pre, post, g, wg);
    lemma_smem_ghost_eq(ctx, post, g, g2);
    assert(tc_inv_pending(ctx, post, g2) && tc_inv_events(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        reveal(tc_inv_events);
        assert(pre.pending_stores.len() == 0) by {
            touch(pre.pending_stores[0]);
        }
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
            ctx,
            g2,
            #[trigger] post.pending_loads[i],
        ) by {
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
        }
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
            ctx,
            g2,
            #[trigger] post.pending_wgmmas[pi],
        ) by {
            let i = lemma_filter_retire_orig(pre.pending_wgmmas, wg, cutoff, pi);
            assert(tc_pending_wgmma_ok(ctx, g, pre.pending_wgmmas[i]));
        }
    }
    lemma_s2_wait_threads(ctx, pre, post, g, wg);
    lemma_s2_wait_global(ctx, pre, post, g, wg);
    lemma_s2_wait_local(ctx, pre, post, g, wg);
    (post, g2)
}

} // verus!
