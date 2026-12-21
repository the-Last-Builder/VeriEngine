//! Hopper (`TcBackend::Wgmma`) Stage-1 retirement (`wgmma_wait_s1_pc`) and
//! consumer-empty barrier arrival (`arrive_ce_pc`) soundness proofs.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
pub use super::cta_wgmma_arrive_ce::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_s1_retire::*;
use super::cta_wgmma_smem_reads::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Isolated `tc_inv_smem` preservation for `wgmma_wait_s1_pc` (`record_smem_reads_rows` on `Q_wg` and `K[cs]`).
proof fn lemma_wait_s1_smem_ok(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, wg: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_smem(ctx, pre, g),
        g.q_phase is Ready,
        cta_state_shapes(post, ctx.n_threads()),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc
                == ctx.plan.lp.wgmma_wait_s1_pc as nat,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]).pc == (if 128 * wg <= t < 128
                * wg + 128 {
                ctx.plan.pcs.arrive_ce_pc as nat
            } else {
                pre.threads[t].pc
            }),
        ({
            let leader = 128 * wg;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[leader].iter);
            let q0 = ctx.q_wg_smem_base(wg);
            let k0 = ctx.k_slot_addr(cs, 0);
            let cutoff = pre.next_wgmma_group[wg];
            let rr = retired_wgmma_rows(pre.pending_wgmmas, wg, cutoff);
            let clk_wg = post.vclock[leader][leader];
            &&& (match g.slots[cs as int] {
                TcSlotPhase::Readable { arrived, .. } => !arrived[leader],
                _ => false,
            })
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
                rr.contains(r) ==> (q0 <= r && r + 16 <= q0 + (ctx.geo().q_wg_bytes as int)) || (k0
                    <= r && r + 16 <= k0 + (ctx.geo().kv_tile_bytes as int)))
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
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let leader = 128 * wg;
    let cs = tc_c_slot(geo.stages as nat, g.th[leader].iter);
    let q0 = ctx.q_wg_smem_base(wg);
    let k0 = ctx.k_slot_addr(cs, 0);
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
            if 128 * wg <= t < 128 * wg + 128 {
                touch(pre.threads[128 * wg + (t - 128 * wg)]);
            }
        }
    }
    lemma_hopper_vclock_mono_smem(ctx, pre, mid, g);
    touch(ctx.q_tile_addr(wg, 0));
    touch(ctx.q_tile_addr(wg, 1));
    assert(ctx.arena_base() <= q0 && q0 + geo.q_wg_bytes as int <= ctx.arena_base()
        + geo.q_bytes as int);
    lemma_hopper_record_reads(ctx, mid, post, g, (cs, leader), rr);
}

/// Deterministic Stage-1 `WgmmaWaitGroup(0)` step at `wgmma_wait_s1_pc` on warpgroup `wg`.
pub proof fn lemma_hopper_step_wait_s1(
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
                == ctx.plan.lp.wgmma_wait_s1_pc as nat,
    ensures
        hopper_wg_env(ctx).step_wg(pre, post, wg, ctx.plan.lp.wgmma_wait_s1_pc as nat),
        forall|p2: CtaState| #[trigger]
            hopper_wg_env(ctx).step_wg(pre, p2, wg, ctx.plan.lp.wgmma_wait_s1_pc as nat) ==> p2
                == post,
        tc_cta_inv(ctx, post, g),
        tc_wgmma_local_inv(ctx, post, g),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_extract_vt_valid(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.lp.wgmma_wait_s1_pc as nat;
    let leader = 128 * wg;
    let n_s = (4 * geo.d_halves) as nat;
    let wgc = tc_wgmma_ops_per_iter(geo);
    lemma_wg_same_iter(ctx, pre, g, wg, pc);
    assert(cta_state_shapes(pre, n)) by {
        reveal(tc_inv_shapes);
    }
    let post = lemma_wg_step_wait0(hopper_wg_env(ctx), pre, wg, pc);
    let cutoff = pre.next_wgmma_group[wg];
    let d_set = regf32_seq_set(ctx.plan.lp.s_regs@);
    touch(pre.threads[leader + 0]);
    let iter = g.th[leader].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    assert(iter < ctx.num_iters() && match g.slots[cs as int] {
        TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == iter && !arrived[leader],
        _ => false,
    }) by {
        reveal(tc_inv_threads);
        touch(pre.threads[leader + 0]);
        assert(tc_th_loop_ok(ctx, pre, g, leader));
    }
    assert(tc_hopper_s1_pending_ok(ctx, pre, g, wg, n_s, true)) by {
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[leader + 0]);
        let sub0 = tc_wg_sub_epoch(ctx, pc);
        assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int)) by (nonlinear_arith);
        lemma_mod_multiples_vanish(iter as int, sub0 as int, wgc as int);
        lemma_small_mod(sub0, wgc);
        assert(tc_hopper_wg_ok(ctx, pre, g, wg));
    }
    assert forall|i: int|
        0 <= i < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[i]).warpgroup
            == wg as nat implies {
        let pw = pre.pending_wgmmas[i];
        wgmma_is_retired(pw, wg, cutoff) && pw.d_reg_ids == d_set && pw.result_words.len() == 128
            && pw.result_ideals.len() == 128 && (forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_set
                && pw.result_ideals[lt].dom() == d_set)
    } by {
        lemma_filter_elem_in(pre.pending_wgmmas, wg as nat, i);
        let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
        let k = choose|k: int| 0 <= k < wgp.len() && wgp[k] == pre.pending_wgmmas[i];
        touch(wgp[k]);
        assert(wgmma_is_retired(wgp[k], wg, cutoff));
        reveal(tc_inv_pending);
        let pw = pre.pending_wgmmas[i];
        assert(tc_pending_wgmma_ok(ctx, g, pw));
        assert(pw.d_reg_ids == d_set);
        assert forall|lt: int|
            #![trigger pw.result_words[lt]]
            #![trigger pw.result_ideals[lt]]
            0 <= lt < 128 implies pw.result_words[lt].dom() == d_set && pw.result_ideals[lt].dom()
            == d_set by {
            touch(pw.result_words[lt]);
        }
    }
    lemma_wg_retire_effect(pre.pending_wgmmas, wg, cutoff, pre.threads, pre.ideal_regs, d_set);
    lemma_wg_pending_retire(pre.pending_wgmmas, wg as nat, cutoff, wg as nat);
    let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
    touch(wgp[(n_s - 1) as int]);
    let f = |pw: PendingWgmma| pw.warpgroup == wg as nat;
    lemma_seq_filter_elem_in_orig(pre.pending_wgmmas, f, (n_s - 1) as int);
    let k = choose|k: int|
        0 <= k < pre.pending_wgmmas.len() && pre.pending_wgmmas[k] == wgp[(n_s - 1) as int];
    assert(wgp.last() == pre.pending_wgmmas[k]);
    assert forall|lt: int| 0 <= lt < 128 implies {
        let u = 128 * wg + lt;
        let pw = wgp.last();
        &&& (#[trigger] pre.threads[128 * wg + lt]).pc == pc
        &&& g.th[u].iter == iter
        &&& pw.result_words[lt].dom() == d_set && pw.result_ideals[lt].dom() == d_set
        &&& post.threads[u] == spec_with_pc(
            apply_one_wgmma_thread(pre.threads[u], pw.result_words[lt], d_set),
            ctx.plan.pcs.arrive_ce_pc as nat,
        )
        &&& post.ideal_regs[u] == apply_one_wgmma_ideals(
            pre.ideal_regs[u],
            pw.result_ideals[lt],
            d_set,
        )
    } by {
        touch(pre.threads[leader + lt]);
        touch(pre.wg_branch_history[leader + lt]);
        touch(post.threads[leader + lt]);
        touch(pre.pending_wgmmas[k].result_words[lt]);
        assert(g.th[leader + lt].iter == iter);
        touch(wgmma_retire_threads(pre.pending_wgmmas, wg, cutoff, pre.threads)[leader + lt]);
        touch(wgmma_retire_ideals(pre.pending_wgmmas, wg, cutoff, pre.ideal_regs)[leader + lt]);
    }
    lemma_s1_wait_shapes(ctx, pre, post, g, wg);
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
    assert(g.q_phase is Ready) by {
        reveal(tc_inv_threads);
        reveal(tc_wgmma_local_inv);
        assert(tc_th_persist_ok(ctx, pre, g, leader));
    }
    let rr = retired_wgmma_rows(pre.pending_wgmmas, wg, cutoff);
    assert forall|r: int| #[trigger] rr.contains(r) implies {
        let q0 = ctx.q_wg_smem_base(wg);
        let k0 = ctx.k_slot_addr(cs, 0);
        (q0 <= r && r + 16 <= q0 + (geo.q_wg_bytes as int)) || (k0 <= r && r + 16 <= k0 + (
        geo.kv_tile_bytes as int))
    } by {
        let k = choose|k: int| 0 <= k < wgp.len() && (#[trigger] wgp[k]).smem_rows.contains(r);
        touch(wgp[k]);
    }
    touch(post.vclock[leader + 0]);
    lemma_wait_s1_smem_ok(ctx, pre, post, g, wg);
    assert(tc_inv_pending(ctx, post, g) && tc_inv_events(ctx, post, g)) by {
        reveal(tc_inv_pending);
        reveal(tc_inv_events);
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
            ctx,
            g,
            #[trigger] post.pending_wgmmas[pi],
        ) by {
            let f = |p: PendingWgmma| !wgmma_is_retired(p, wg, cutoff);
            lemma_seq_filter_elem_in_orig(pre.pending_wgmmas, f, pi);
        }
    }
    lemma_s1_wait_threads(ctx, pre, post, g, wg);
    lemma_s1_wait_local(ctx, pre, post, g, wg);
    post
}

} // verus!
