//! Common control and barrier facts after all threads reach the reuse barrier.
use super::cta_ctx::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_clock(pre: CtaState, post: CtaState) -> bool {
    let n = pre.threads.len();
    &&& cta_state_shapes(pre, n) && cta_state_shapes(post, n)
    &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
        == pre.barrier_phase_tma
    &&& post.consumer_cursor == pre.consumer_cursor
    &&& (forall|t: int, u: int|
        0 <= t < n && 0 <= u < n ==> #[trigger] post.vclock[t][u] >= pre.vclock[t][u])
    &&& (forall|t: int, mb: int|
        0 <= t < n && #[trigger] pre.tma_acquired[t].dom().contains(mb)
            ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
            >= pre.tma_acquired[t][mb])
    &&& (forall|t: int, a: int|
        0 <= t < n && barrier_visible_to(pre, t, a) ==> #[trigger] barrier_visible_to(post, t, a))
}

pub proof fn lemma_epi_clock(pre: CtaState, post: CtaState)
    requires
        cta_state_shapes(pre, pre.threads.len()),
        cta_state_shapes(post, pre.threads.len()),
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor,
        forall|t: int, u: int|
            0 <= t < pre.threads.len() && 0 <= u < pre.threads.len()
                ==> #[trigger] post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int|
            0 <= t < pre.threads.len() && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
        (post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock) || (exists|t: int|
            post.barrier_released == #[trigger] next_barrier_released(pre, t)
                && post.barrier_release_clock == next_barrier_release_clock(
                pre,
                t,
                pre.vclock[t][t] + 1,
            )),
    ensures
        epi_clock(pre, post),
{
    assert forall|t: int, a: int|
        0 <= t < pre.threads.len() && barrier_visible_to(
            pre,
            t,
            a,
        ) implies #[trigger] barrier_visible_to(post, t, a) by {
        let u = pre.barrier_init_owner[a] as int;
        assert(post.vclock[t][u] >= pre.vclock[t][u]);
    }
}

pub proof fn lemma_epi_barriers(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g),
        epi_clock(pre, post),
        pre.threads.len() == ctx.n_threads(),
        epi_drained(ctx, pre, g),
        g2.th == g.th,
        g2.slots == g.slots,
        g2.q_phase is ReusedForO,
        g.q_phase is Ready || g.q_phase is ReusedForO,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc
                >= ctx.plan.pcs.epi_bar0_pc as nat && post.threads[t].pc
                > ctx.plan.pcs.epi_bar0_pc as nat,
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_barriers);
    let qb = ctx.q_bar_addr();
    assert(tc_bar_thread_ok(ctx, pre, g, 0));
    assert(barrier_visible_to(post, 0, qb));
    assert forall|si: nat| si < ctx.geo().stages implies #[trigger] tc_bar_slot_ok(
        ctx,
        post,
        g2,
        si,
    ) by {
        assert(tc_bar_slot_ok(ctx, pre, g, si));
        assert(barrier_visible_to(post, 0, ctx.full_bar_addr(si)) && barrier_visible_to(
            post,
            0,
            ctx.empty_bar_addr(si),
        ));
    }
    assert forall|t: int| 0 <= t < ctx.n_threads() implies #[trigger] tc_bar_thread_ok(
        ctx,
        post,
        g2,
        t,
    ) by {
        assert(tc_bar_thread_ok(ctx, pre, g, t));
        if g.th[t].q_waited {
            assert(pre.tma_acquired[t].dom().contains(qb));
        }
        assert forall|si: nat| si < ctx.geo().stages implies {
            let fm = #[trigger] ctx.full_bar_addr(si);
            let lap = g.th[t].slot_laps[si as int];
            &&& barrier_visible_to(post, t, fm) && barrier_visible_to(
                post,
                t,
                ctx.empty_bar_addr(si),
            )
            &&& (lap > 0 ==> tma_has_acquired(post.tma_acquired[t], fm, (lap - 1) as nat))
        } by {
            let fm = ctx.full_bar_addr(si);
            if g.th[t].slot_laps[si as int] > 0 {
                assert(pre.tma_acquired[t].dom().contains(fm));
            }
        }
    }
}

/// Only the store leader may change general registers after the last block barrier.
pub open spec fn epi_regs(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int) -> bool {
    let a = pre.threads[t];
    let b = post.threads[t];
    &&& a.f == b.f && a.rd == b.rd && a.p == b.p && pre.ideal_regs[t] == post.ideal_regs[t]
    &&& spec_state_well_formed(b) && spec_state_reg_counts_match(b, &ctx.p)
    &&& (forall|r: Reg32|
        persist_r_ids(&ctx.plan.regs).contains(r.id) ==> #[trigger] spec_current_r(b, r)
            == spec_current_r(a, r))
    &&& (b.pc >= ctx.plan.pcs.epi_st_pc as nat ==> spec_current_r(b, ctx.plan.epi.warp_row_r) == Ok(
        ctx.t_warp(t) * 16 + ctx.t_lane(t) % 16,
    ))
}

/// These steps leave the numerical accumulator and normalized outputs unchanged.
proof fn lemma_epi_thread(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads[t].pc >= ctx.plan.pcs.epi_bar0_pc as nat,
        post.threads[t].pc > ctx.plan.pcs.epi_bar0_pc as nat,
        g2.th == g.th,
        g2.row_scores == g.row_scores,
        g2.q_phase is ReusedForO,
        epi_regs(ctx, pre, post, t),
        tc_epi_store_ok(ctx, post, g2),
        tc_epi_st_ok(ctx, post, g2, t),
        epi_queue(ctx, post, g2),
        post.threads[t].pc > ctx.plan.pcs.epi_bar1_pc as nat ==> g2.epi.bar1_done,
        t > 0 ==> !((ctx.plan.pcs.epi_store_if_pc as nat) < post.threads[t].pc
            < ctx.plan.epi.store_end_pc as nat),
    ensures
        tc_th_persist_ok(ctx, post, g2, t),
        tc_th_epi_ok(ctx, post, g2, t),
{
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(verikernel_model::hardware::scalar::cvt_rn_bf16_f32);
    lemma_epi_layout(ctx);
    reveal(tc_inv_threads);
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_epi_ok(ctx, pre, g, t));
    assert(tc_th_persist_ok(ctx, post, g2, t));
    if t == 0 && post.threads[0].pc >= ctx.plan.epi.store_end_pc as nat {
        assert forall|ti: int|
            0 <= ti < ctx.geo().n_wgs
                * ctx.geo().d_halves implies #[trigger] g2.epi.store_retired[ti] by {
            assert(epi_item(
                post.pending_stores,
                ctx.arena_base(),
                g2.epi.stores_issued,
                g2.epi.store_read,
                g2.epi.store_retired,
                ti,
            ));
        }
    }
}

pub proof fn lemma_epi_control(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        epi_clock(pre, post),
        epi_drained(ctx, pre, g),
        g.q_phase is Ready || g.q_phase is ReusedForO,
        g2.q_phase is ReusedForO,
        g2.th == g.th,
        g2.slots == g.slots,
        g2.vt == g.vt,
        g2.row_scores == g.row_scores,
        tc_epi_store_ok(ctx, post, g2),
        epi_queue(ctx, post, g2),
        epi_bytes(ctx, post, g2),
        g2.epi.warps_done.len() == g.epi.warps_done.len(),
        g2.epi.fenced.len() == g.epi.fenced.len(),
        g2.epi.store_read.len() == g.epi.store_read.len(),
        g2.epi.store_retired.len() == g.epi.store_retired.len(),
        g2.epi.store_ev_base.len() == g.epi.store_ev_base.len(),
        post.wg_reg_cap == pre.wg_reg_cap,
        post.block_branch_history == pre.block_branch_history,
        post.warp_branch_history == pre.warp_branch_history,
        post.wg_branch_history == pre.wg_branch_history,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> {
                let x = (#[trigger] pre.threads[t]).pc;
                let y = post.threads[t].pc;
                let p = ctx.plan.pcs;
                &&& x >= p.epi_bar0_pc as nat && (p.epi_bar0_pc as nat) < y <= p.ret_pc as nat
                &&& (y > p.epi_bar1_pc as nat ==> g2.epi.bar1_done)
                &&& (t > 0 ==> !((p.epi_store_if_pc as nat) < y < ctx.plan.epi.store_end_pc as nat))
                &&& post.bar_epoch[t] == pre.bar_epoch[t] + (if epi_pc_is_block(ctx, x) && x < y {
                    1nat
                } else {
                    0nat
                })
                &&& (x <= p.epi_bar1_pc as nat && y > p.epi_bar1_pc as nat ==> x
                    == p.epi_bar1_pc as nat)
                &&& x <= y && epi_regs(ctx, pre, post, t) && tc_epi_st_ok(ctx, post, g2, t)
                &&& (post.threads[t].mem == pre.threads[t].mem && g2.epi.store_retired
                    == g.epi.store_retired || t > 0 && post.threads[t].mem == pre.threads[t].mem
                    || t == 0 && exists|i: int|
                    0 <= i < g2.epi.store_retired.len() && #[trigger] g2.epi.store_retired[i])
            },
    ensures
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_threads(ctx, post, g2),
        tc_epi_local_inv(ctx, post, g2),
{
    lemma_epi_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    lemma_epi_barriers(ctx, pre, post, g, g2);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let pc = (#[trigger] post.threads[t]).pc;
        &&& post.bar_epoch[t] == tc_bar_epoch_of(ctx, g2.th[t].iter, pc)
        &&& tc_th_persist_ok(ctx, post, g2, t) && tc_th_epi_ok(ctx, post, g2, t)
        &&& tc_epi_st_ok(ctx, post, g2, t)
    } by {
        assert(epi_regs(ctx, pre, post, t));
        lemma_epi_thread(ctx, pre, post, g, g2, t);
    }
    let geo = ctx.geo();
    let n_tiles = (geo.n_wgs * geo.d_halves) as nat;
    assert forall|t: int| #![trigger post.threads[t]] 0 <= t < ctx.n_threads() implies {
        let th = post.threads[t];
        let gt = g2.th[t];
        &&& th.pc < ctx.lines().len()
        &&& spec_state_well_formed(th)
        &&& spec_state_reg_counts_match(th, &ctx.p)
        &&& gt.iter <= ctx.num_iters()
        &&& gt.slot_laps.len() == geo.stages as nat && gt.empty_laps.len() == geo.stages as nat
        &&& gt.s1_dots.len() == geo.s_reg_count() && gt.s_scaled.len() == geo.s_reg_count()
        &&& gt.p_f32.len() == geo.s_reg_count() && gt.p_bf16.len() == geo.s_reg_count()
        &&& gt.o_acc.len() == geo.o_reg_count() && gt.o_tile.len() == geo.o_reg_count()
        &&& gt.o_norm_f32.len() == geo.o_reg_count() && gt.o_out_bf16.len() == geo.o_reg_count()
        &&& post.bar_epoch[t] == tc_bar_epoch_of(ctx, gt.iter, th.pc)
        &&& post.block_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Block)
        &&& post.warp_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warp)
        &&& post.wg_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warpgroup)
        &&& (t > 0 ==> th.mem == ctx.mem)
        &&& (t == 0 && (forall|ti: int| 0 <= ti < n_tiles ==> !#[trigger] g2.epi.store_retired[ti])
            ==> th.mem == ctx.mem)
    } by {
        assert(epi_regs(ctx, pre, post, t));
        assert(pre.threads[t].pc >= ctx.plan.pcs.epi_bar0_pc as nat);
        assert(tc_th_epi_ok(ctx, post, g2, t));
        if t == 0 && g2.epi.store_retired != g.epi.store_retired {
            let i = choose|i: int|
                0 <= i < g2.epi.store_retired.len() && #[trigger] g2.epi.store_retired[i];
            assert(0 <= i < n_tiles);
        }
    }
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
}

pub proof fn lemma_epi_events(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        tc_inv_events(ctx, pre, g),
        pre.events == post.events,
        pre.global_ideal == post.global_ideal,
        g2.epi.store_retired == g.epi.store_retired,
        g2.epi.store_ev_base == g.epi.store_ev_base,
    ensures
        tc_inv_events(ctx, post, g2),
{
    reveal(tc_inv_events);
}

} // verus!
