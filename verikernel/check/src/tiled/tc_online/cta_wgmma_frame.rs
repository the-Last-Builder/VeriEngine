//! Reusable CTA invariant preservation, barrier/vclock monotonicity, and WGMMA
//! register-hazard helpers for Hopper (`TcBackend::Wgmma`).
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
pub use super::cta_wgmma_geo::*;
use super::cta_wgmma_inv::*;
pub use super::cta_wgmma_seq::*;
pub use super::cta_wgmma_smem_frame::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Monotone `vclock` / `tma_acquired` frame for `tc_inv_barriers` when barriers & cursors are unchanged.
pub proof fn lemma_hopper_vclock_mono_barriers(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_shapes(ctx, pre, g), cta_state_shapes(post, ctx.n_threads()),
        tc_inv_barriers(ctx, pre, g), ctx.n_threads() > 0,
        pre.threads[0].pc > ctx.plan.pcs.bar0_pc as nat && post.threads[0].pc > ctx.plan.pcs.bar0_pc as nat,
        forall|t: int| 0 <= t < ctx.n_threads() ==>
            ((#[trigger] post.threads[t]).pc > ctx.plan.pcs.bar0_pc as nat) == (pre.threads[t].pc > ctx.plan.pcs.bar0_pc as nat),
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads,
        forall|t: int, u: int| 0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int| 0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
            post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb],
    ensures
        tc_inv_barriers(ctx, post, g),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_barriers);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let qb = ctx.q_bar_addr();
    assert(pre.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat && post.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat);
    assert forall|t: int| 0 <= t < n implies {
        let gt = #[trigger] g.th[t];
        &&& (post.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(post, t, qb)
            && (forall|si: nat| si < geo.stages ==> barrier_visible_to(post, t, #[trigger] ctx.full_bar_addr(si))
                && barrier_visible_to(post, t, ctx.empty_bar_addr(si))))
        &&& (gt.q_waited ==> post.consumer_cursor[t].get(qb) == Some(1nat) && tma_has_acquired(post.tma_acquired[t], qb, 0nat))
        &&& (!gt.q_waited ==> !post.consumer_cursor[t].dom().contains(qb))
        &&& (forall|si: nat| si < geo.stages ==> {
            let fm = #[trigger] ctx.full_bar_addr(si);
            let lap = gt.slot_laps[si as int];
            &&& (lap == 0 ==> !post.consumer_cursor[t].dom().contains(fm))
            &&& (lap > 0 ==> post.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(post.tma_acquired[t], fm, (lap - 1) as nat))
        })
        &&& (t == 0 ==> forall|si: nat| si < geo.stages ==> {
            let em = #[trigger] ctx.empty_bar_addr(si);
            let lap = gt.empty_laps[si as int];
            &&& (lap == 0 ==> !post.consumer_cursor[0].dom().contains(em))
            &&& (lap > 0 ==> post.consumer_cursor[0].get(em) == Some(lap))
        })
    } by {
        let _ = (g.th[t], post.threads[t], pre.tma_acquired[t].dom().contains(qb));
        if post.threads[t].pc > ctx.plan.pcs.bar0_pc as nat {
            assert(barrier_visible_to(pre, t, qb));
            let ow = pre.barrier_init_owner[qb] as int;
            assert(0 <= ow < n && post.vclock[t][ow] >= pre.vclock[t][ow]);
            assert forall|si: nat| si < geo.stages implies barrier_visible_to(post, t, #[trigger] ctx.full_bar_addr(si))
                && barrier_visible_to(post, t, ctx.empty_bar_addr(si)) by {
                let fm = ctx.full_bar_addr(si);
                let em = ctx.empty_bar_addr(si);
                assert(barrier_visible_to(pre, t, fm) && barrier_visible_to(pre, t, em));
                let of = pre.barrier_init_owner[fm] as int;
                let oe = pre.barrier_init_owner[em] as int;
                assert(post.vclock[t][of] >= pre.vclock[t][of] && post.vclock[t][oe] >= pre.vclock[t][oe]);
            }
        }
        assert forall|si: nat| si < geo.stages implies {
            let fm = #[trigger] ctx.full_bar_addr(si);
            g.th[t].slot_laps[si as int] > 0 ==> tma_has_acquired(post.tma_acquired[t], fm, (g.th[t].slot_laps[si as int] - 1) as nat)
        } by {
            let fm = ctx.full_bar_addr(si);
            if g.th[t].slot_laps[si as int] > 0 { assert(pre.tma_acquired[t].dom().contains(fm)); }
        }
    }
    assert forall|si: nat| si < geo.stages implies {
        let fm = #[trigger] ctx.full_bar_addr(si);
        let em = ctx.empty_bar_addr(si);
        match g.slots[si as int] {
            TcSlotPhase::Filling { ep, .. } if ep > 0 =>
                (forall|u: int| 0 <= u < n ==> post.vclock[0][u] >= post.barrier_phase_vclock[(em, (ep - 1) as nat)][u])
                    && tma_has_acquired(post.tma_acquired[0], fm, (ep - 1) as nat),
            _ => true,
        }
    } by {
        let fm = ctx.full_bar_addr(si);
        match g.slots[si as int] {
            TcSlotPhase::Filling { ep, .. } if ep > 0 => { assert(pre.tma_acquired[0].dom().contains(fm)); },
            _ => {},
        }
    }
}

proof fn lemma_hopper_pure_persist(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.geo().backend == TcBackend::Wgmma && (ctx.geo().d_halves == 1 || ctx.geo().d_halves == 2),
        0 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()),
        tc_th_persist_ok(ctx, pre, g, t),
        ctx.plan.pcs.loop_hdr_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.advance_pc as nat - 1,
        ctx.plan.pcs.advance_pc < ctx.plan.pcs.loop_latch_pc && ctx.plan.pcs.loop_latch_pc < ctx.plan.pcs.loop_exit_pc,
        (pre.threads[t].pc < (ctx.plan.pcs.rescale_pc + 8) as nat) == (pre.threads[t].pc + 1 < (ctx.plan.pcs.rescale_pc + 8) as nat),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p,
        post.ideal_regs[t] == pre.ideal_regs[t] && post.global_ideal == pre.global_ideal,
        post.threads[t].r.len() == pre.threads[t].r.len() && post.threads[t].rd.len() == pre.threads[t].rd.len(),
        forall|id: u32| (persist_r_ids(&ctx.plan.regs).contains(id) || loop_state_r_ids(&ctx.plan.regs).contains(id))
            && (id as int) < pre.threads[t].r.len() ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
        forall|id: u32| persist_rd_ids(&ctx.plan.regs).contains(id) && (id as int) < pre.threads[t].rd.len()
            ==> post.threads[t].rd[id as int] == pre.threads[t].rd[id as int],
    ensures
        tc_th_persist_ok(ctx, post, g, t),
{
    let regs = &ctx.plan.regs;
    assert(persist_r_ids(regs).contains(regs.head.id) && persist_r_ids(regs).contains(regs.batch.id)
        && persist_r_ids(regs).contains(regs.kv_head.id) && persist_r_ids(regs).contains(regs.q_cta_row0.id)
        && persist_r_ids(regs).contains(regs.kv_limit.id) && persist_r_ids(regs).contains(regs.q_wg_row0.id)
        && persist_r_ids(regs).contains(regs.arena_base.id) && persist_r_ids(regs).contains(regs.full_base.id)
        && persist_r_ids(regs).contains(regs.empty_base.id) && persist_r_ids(regs).contains(regs.q_wg_smem.id)
        && persist_r_ids(regs).contains(regs.d0.id) && persist_r_ids(regs).contains(regs.row0_glob.id)
        && persist_r_ids(regs).contains(regs.pair.id) && persist_r_ids(regs).contains(regs.lane_lo16.id)
        && persist_r_ids(regs).contains(regs.col_lane.id) && persist_r_ids(regs).contains(regs.warp->Some_0.id)
        && persist_r_ids(regs).contains(regs.gwarp->Some_0.id) && persist_r_ids(regs).contains(regs.dst_row_lane->Some_0.id)
        && persist_r_ids(regs).contains(regs.dst_col_lane->Some_0.id));
    if ctx.geo().d_halves == 2 {
        assert(persist_r_ids(regs).contains(regs.d64->Some_0.id) && persist_rd_ids(regs).contains(regs.dq1->Some_0.id));
    }
    assert(persist_rd_ids(regs).contains(regs.desc_k.id) && persist_rd_ids(regs).contains(regs.desc_v.id)
        && persist_rd_ids(regs).contains(regs.dq0->Some_0.id) && persist_rd_ids(regs).contains(regs.dvt0->Some_0.id));
    assert(loop_state_r_ids(regs).contains(regs.kv_j.id) && loop_state_r_ids(regs).contains(regs.c_slot.id)
        && loop_state_r_ids(regs).contains(regs.c_par.id) && loop_state_r_ids(regs).contains(regs.p_slot.id)
        && loop_state_r_ids(regs).contains(regs.p_par.id) && loop_state_r_ids(regs).contains(regs.k_prod.id));
}

proof fn lemma_hopper_pure_loop(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()),
        tc_th_loop_ok(ctx, pre, g, t),
        ctx.plan.lp.lsc@.len() == 16,
        ({
            let pc = pre.threads[t].pc as int;
            let pcs = ctx.plan.pcs;
            let lp = &ctx.plan.lp;
            (pcs.stage1_pc as int <= pc < s1_commit_pc(ctx))
                || (lp.vt_start_pc as int <= pc < lp.vt_fence_pc as int)
                || (pcs.stage2_pc as int <= pc < pcs.advance_pc as int - 1)
        }),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p,
        post.ideal_regs[t] == pre.ideal_regs[t] && post.global_ideal == pre.global_ideal,
        post.threads[t].r.len() == pre.threads[t].r.len(),
        (ctx.plan.lp.lsc@[15].id as int) < pre.threads[t].r.len()
            && post.threads[t].r[ctx.plan.lp.lsc@[15].id as int] == pre.threads[t].r[ctx.plan.lp.lsc@[15].id as int],
        pre.threads[t].pc < ctx.plan.pcs.arrive_ce_pc as nat ==>
            (ctx.plan.lp.lsc@[14].id as int) < pre.threads[t].r.len()
                && post.threads[t].r[ctx.plan.lp.lsc@[14].id as int] == pre.threads[t].r[ctx.plan.lp.lsc@[14].id as int],
        pre.threads[t].pc <= ctx.plan.pcs.after_s1_pc as nat ==>
            (ctx.plan.lp.lsc@[2].id as int) < pre.threads[t].r.len()
                && post.threads[t].r[ctx.plan.lp.lsc@[2].id as int] == pre.threads[t].r[ctx.plan.lp.lsc@[2].id as int],
        pre.threads[t].pc >= ctx.plan.pcs.stage2_pc as nat ==>
            post.threads[t].r == pre.threads[t].r && post.packed_regs[t] == pre.packed_regs[t],
    ensures
        tc_th_loop_ok(ctx, post, g, t),
{
    lemma_hopper_pcs_order(ctx);
}

/// Unchanged thread frame for all four per-thread invariants (`prologue`/`persist`/`loop`/`epi`).
pub proof fn lemma_hopper_th_unchanged(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, u: int)
    requires
        0 <= u < ctx.n_threads(),
        post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
            && post.packed_regs[u] == pre.packed_regs[u] && post.global_ideal == pre.global_ideal,
        g2.th[u] == g.th[u] && g2.q_phase == g.q_phase && g2.slots == g.slots
            && g2.epi == g.epi && g2.row_scores == g.row_scores,
    ensures
        tc_th_prologue_ok(ctx, pre, g, u) ==> tc_th_prologue_ok(ctx, post, g2, u),
        tc_th_persist_ok(ctx, pre, g, u) ==> tc_th_persist_ok(ctx, post, g2, u),
        tc_th_loop_ok(ctx, pre, g, u) ==> tc_th_loop_ok(ctx, post, g2, u),
        tc_th_epi_ok(ctx, pre, g, u) ==> tc_th_epi_ok(ctx, post, g2, u),
{
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(tc_weight_ideal);
    hide(TcCtaCtx::row_dot);
    hide(TcCtaCtx::row_vecs);
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(verikernel_model::ideal::ideal_reg);
    let gt = g.th[u];
    assert(g2.th[u].s1_dots == gt.s1_dots && g2.th[u].s_scaled == gt.s_scaled);
    assert(g2.th[u].p_bf16 == gt.p_bf16 && g2.th[u].o_tile == gt.o_tile && g2.th[u].o_acc == gt.o_acc);
    assert(tc_th_loop_ok(ctx, pre, g, u) ==> tc_th_loop_ok(ctx, post, g2, u));
}

proof fn lemma_hopper_pure_threads(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()), cta_nonbranch_frame(pre, post, t),
        tc_inv_threads(ctx, pre, g), ctx.plan.lp.lsc@.len() == 16,
        ({
            let pc = pre.threads[t].pc as int;
            let pcs = ctx.plan.pcs;
            let lp = &ctx.plan.lp;
            (pcs.stage1_pc as int <= pc < s1_commit_pc(ctx))
                || (lp.vt_start_pc as int <= pc < lp.vt_fence_pc as int)
                || (pcs.stage2_pc as int <= pc < pcs.advance_pc as int - 1)
        }),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p,
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.threads[t].r.len() == pre.threads[t].r.len() && post.threads[t].rd.len() == pre.threads[t].rd.len(),
        forall|id: u32| (persist_r_ids(&ctx.plan.regs).contains(id) || loop_state_r_ids(&ctx.plan.regs).contains(id)
            || id == ctx.plan.lp.lsc@[15].id) && (id as int) < pre.threads[t].r.len()
            ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
        forall|id: u32| persist_rd_ids(&ctx.plan.regs).contains(id) && (id as int) < pre.threads[t].rd.len()
            ==> post.threads[t].rd[id as int] == pre.threads[t].rd[id as int],
        (ctx.plan.lp.lsc@[15].id as int) < pre.threads[t].r.len(),
        pre.threads[t].pc < ctx.plan.pcs.arrive_ce_pc as nat ==>
            (ctx.plan.lp.lsc@[14].id as int) < pre.threads[t].r.len()
                && post.threads[t].r[ctx.plan.lp.lsc@[14].id as int] == pre.threads[t].r[ctx.plan.lp.lsc@[14].id as int],
        pre.threads[t].pc <= ctx.plan.pcs.after_s1_pc as nat ==>
            (ctx.plan.lp.lsc@[2].id as int) < pre.threads[t].r.len()
                && post.threads[t].r[ctx.plan.lp.lsc@[2].id as int] == pre.threads[t].r[ctx.plan.lp.lsc@[2].id as int],
        pre.threads[t].pc >= ctx.plan.pcs.stage2_pc as nat ==>
            post.threads[t].r == pre.threads[t].r && post.packed_regs[t] == pre.packed_regs[t],
    ensures
        tc_inv_threads(ctx, post, g),
{
    hide(tc_th_prologue_ok);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_hopper_pcs_order(ctx);
    reveal(tc_inv_threads);
    let pcs = ctx.plan.pcs;
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let upc = (#[trigger] post.threads[u]).pc;
        if upc < pcs.loop_hdr_pc as nat { tc_th_prologue_ok(ctx, post, g, u) }
        else if upc < pcs.loop_exit_pc as nat { tc_th_persist_ok(ctx, post, g, u) && tc_th_loop_ok(ctx, post, g, u) }
        else { tc_th_persist_ok(ctx, post, g, u) && tc_th_epi_ok(ctx, post, g, u) }
    } by {
        let _ = pre.threads[u];
        if u == t {
            lemma_hopper_pure_persist(ctx, pre, post, g, t);
            lemma_hopper_pure_loop(ctx, pre, post, g, t);
        } else {
            lemma_hopper_th_unchanged(ctx, pre, post, g, g, u);
        }
    }
}

/// Reusable preservation of all 6 `tc_cta_inv` clauses under a pure Hopper single-thread
/// `Reg32`/`Reg64` step on thread `t` that preserves all persistent/loop/live registers.
pub proof fn lemma_hopper_pure_preserves_cta_inv(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g), cta_state_shapes(pre, ctx.n_threads()), cta_nonbranch_frame(pre, post, t),
        pre.threads[0].pc > ctx.plan.pcs.bar0_pc as nat,
        ctx.plan.lp.lsc@.len() == 16,
        ({
            let pc = pre.threads[t].pc as int;
            let pcs = ctx.plan.pcs;
            let lp = &ctx.plan.lp;
            (pcs.stage1_pc as int <= pc < s1_commit_pc(ctx))
                || (lp.vt_start_pc as int <= pc < lp.vt_fence_pc as int)
                || (pcs.stage2_pc as int <= pc < pcs.advance_pc as int - 1)
        }),
        post.threads[t].pc == pre.threads[t].pc + 1,
        spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(post.threads[t], &ctx.p),
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].f == pre.threads[t].f
            && post.threads[t].p == pre.threads[t].p && post.ideal_regs[t] == pre.ideal_regs[t],
        forall|id: u32| (persist_r_ids(&ctx.plan.regs).contains(id) || loop_state_r_ids(&ctx.plan.regs).contains(id)
            || id == ctx.plan.lp.lsc@[15].id) && (id as int) < pre.threads[t].r.len()
            ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
        forall|id: u32| persist_rd_ids(&ctx.plan.regs).contains(id) && (id as int) < pre.threads[t].rd.len()
            ==> post.threads[t].rd[id as int] == pre.threads[t].rd[id as int],
        (ctx.plan.lp.lsc@[15].id as int) < pre.threads[t].r.len(),
        pre.threads[t].pc < ctx.plan.pcs.arrive_ce_pc as nat ==>
            (ctx.plan.lp.lsc@[14].id as int) < pre.threads[t].r.len()
                && post.threads[t].r[ctx.plan.lp.lsc@[14].id as int] == pre.threads[t].r[ctx.plan.lp.lsc@[14].id as int],
        pre.threads[t].pc <= ctx.plan.pcs.after_s1_pc as nat ==>
            (ctx.plan.lp.lsc@[2].id as int) < pre.threads[t].r.len()
                && post.threads[t].r[ctx.plan.lp.lsc@[2].id as int] == pre.threads[t].r[ctx.plan.lp.lsc@[2].id as int],
        pre.threads[t].pc >= ctx.plan.pcs.stage2_pc as nat ==>
            post.threads[t].r == pre.threads[t].r && post.packed_regs[t] == pre.packed_regs[t],
    ensures
        tc_cta_inv(ctx, post, g),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    let n = ctx.n_threads();
    let pc = pre.threads[t].pc;
    assert(tc_inv_shapes(ctx, post, g) && post.threads[t].r.len() == pre.threads[t].r.len()
        && post.threads[t].rd.len() == pre.threads[t].rd.len()
        && g.th.len() == n && g.vt.warps_done.len() == n / 32) by {
        reveal(tc_inv_shapes);
        let _ = pre.threads[t];
        assert(tc_bar_epoch_of(ctx, g.th[t].iter, pc + 1) == tc_bar_epoch_of(ctx, g.th[t].iter, pc));
        assert(tc_hist_of(ctx, g.th[t].iter, pc + 1, CollectiveScope::Block) == tc_hist_of(ctx, g.th[t].iter, pc, CollectiveScope::Block)
            && tc_hist_of(ctx, g.th[t].iter, pc + 1, CollectiveScope::Warp) == tc_hist_of(ctx, g.th[t].iter, pc, CollectiveScope::Warp)
            && tc_hist_of(ctx, g.th[t].iter, pc + 1, CollectiveScope::Warpgroup) == tc_hist_of(ctx, g.th[t].iter, pc, CollectiveScope::Warpgroup));
        assert forall|u: int| 0 <= u < n implies {
            let th = #[trigger] post.threads[u];
            let gt = g.th[u];
            &&& th.pc < ctx.lines().len() && spec_state_well_formed(th) && spec_state_reg_counts_match(th, &ctx.p)
            &&& post.bar_epoch[u] == tc_bar_epoch_of(ctx, gt.iter, th.pc)
            &&& post.block_branch_history[u] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Block)
            &&& post.warp_branch_history[u] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warp)
            &&& post.wg_branch_history[u] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warpgroup)
            &&& (u > 0 ==> th.mem == ctx.mem)
            &&& (u == 0 && (forall|ti: int| 0 <= ti < (ctx.geo().n_wgs * ctx.geo().d_halves) as int ==> !#[trigger] g.epi.store_retired[ti]) ==> th.mem == ctx.mem)
        } by { let _ = pre.threads[u]; }
    }
    assert(post.threads[0].pc > ctx.plan.pcs.bar0_pc as nat) by { let _ = (pre.threads[0], post.threads[0]); }
    assert forall|u: int| 0 <= u < n implies
        ((#[trigger] post.threads[u]).pc > ctx.plan.pcs.bar0_pc as nat) == (pre.threads[u].pc > ctx.plan.pcs.bar0_pc as nat)
        && ((post.threads[u].pc > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[u].pc > ctx.plan.lp.vt_bar_post_pc as nat))
        && ((ctx.plan.lp.vt_start_pc as nat <= post.threads[u].pc < ctx.plan.lp.vt_fence_pc as nat)
            ==> (ctx.plan.lp.vt_start_pc as nat <= pre.threads[u].pc < ctx.plan.lp.vt_fence_pc as nat)) by {
        let _ = pre.threads[u];
    }
    lemma_hopper_vclock_mono_barriers(ctx, pre, post, g);
    lemma_hopper_vclock_mono_smem(ctx, pre, post, g);
    assert(tc_inv_pending(ctx, post, g)) by { reveal(tc_inv_pending); }
    assert(tc_inv_events(ctx, post, g)) by { reveal(tc_inv_events); }
    lemma_hopper_pure_threads(ctx, pre, post, g, t);
}

/// Preservation of `spec_state_well_formed` and `spec_state_reg_counts_match` under `spec_set_r`/`spec_set_rd`/`spec_with_pc`.
pub proof fn lemma_hopper_wf_set_reg(p: &KernelProgram, th: ThreadState, dst_r: Reg32, dst_rd: Reg64, val: int, npc: nat)
    requires spec_state_well_formed(th), spec_state_reg_counts_match(th, p),
    ensures
        spec_state_well_formed(spec_with_pc(th, npc)) && spec_state_reg_counts_match(spec_with_pc(th, npc), p),
        (dst_r.id as int) < th.r.len() && 0 <= val <= u32::MAX as int ==>
            spec_state_well_formed(spec_with_pc(spec_set_r(th, dst_r.id, val), npc))
                && spec_state_reg_counts_match(spec_with_pc(spec_set_r(th, dst_r.id, val), npc), p),
        (dst_rd.id as int) < th.rd.len() && 0 <= val <= u64::MAX as int ==>
            spec_state_well_formed(spec_with_pc(spec_set_rd(th, dst_rd.id, val), npc))
                && spec_state_reg_counts_match(spec_with_pc(spec_set_rd(th, dst_rd.id, val), npc), p),
{}

/// Any non-F32/non-lsc-write single-thread instruction is `wgmma_reg_hazard_free`.
pub proof fn lemma_hopper_hazard_free_u32_u64(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, inst: KernelInst)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, st, g), cta_state_shapes(st, ctx.n_threads()), tc_wgmma_local_inv(ctx, st, g),
        forall|id: u32| !#[trigger] inst_touches_f(inst, id),
        (forall|id: u32| !#[trigger] inst_writes_r(inst, id))
            || (ctx.plan.pcs.loop_hdr_pc as nat <= st.threads[t].pc < ctx.plan.pcs.stage2_pc as nat),
    ensures
        wgmma_reg_hazard_free(st.pending_wgmmas, t, inst),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_wgmma_local_inv);
    let wg = t / 128;
    let leader = 128 * wg;
    let lt = t - leader;
    assert(0 <= wg < ctx.geo().n_wgs as int && 0 <= lt < 128 && leader + lt == t);
    assert(tc_hopper_wg_ok(ctx, st, g, wg));
    let n_s = (4 * ctx.geo().d_halves) as nat;
    let wgc = tc_wgmma_ops_per_iter(ctx.geo());
    assert forall|i: int| 0 <= i < st.pending_wgmmas.len() && (#[trigger] st.pending_wgmmas[i]).warpgroup == wg as nat
        implies (forall|id: u32| #[trigger] st.pending_wgmmas[i].d_reg_ids.contains(id) ==> !inst_touches_f(inst, id))
            && (forall|id: u32| #[trigger] st.pending_wgmmas[i].a_reg_ids.contains(id) ==> !inst_writes_r(inst, id)) by {
        if ctx.plan.pcs.loop_hdr_pc as nat <= st.threads[t].pc < ctx.plan.pcs.stage2_pc as nat {
            let _ = st.threads[leader + lt];
            let sub_t = tc_wg_sub_epoch(ctx, st.threads[t].pc);
            assert(sub_t <= n_s + 3 && sub_t < wgc);
            assert((g.th[t].iter as int) * (wgc as int) == (wgc as int) * (g.th[t].iter as int)) by (nonlinear_arith);
            vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(g.th[t].iter as int, sub_t as int, wgc as int);
            vstd::arithmetic::div_mod::lemma_small_mod(sub_t, wgc);
            assert(tc_wg_epoch_of(ctx, g.th[leader].iter, st.threads[leader].pc) % wgc == sub_t);
            lemma_filter_elem_in(st.pending_wgmmas, wg as nat, i);
            let wgp = wg_pending(st.pending_wgmmas, wg as nat);
            let k = choose|k: int| 0 <= k < wgp.len() && wgp[k] == st.pending_wgmmas[i];
            let _ = wgp[k];
            assert(st.pending_wgmmas[i].a_reg_ids == Set::<u32>::empty());
        }
    }
}

} // verus!
