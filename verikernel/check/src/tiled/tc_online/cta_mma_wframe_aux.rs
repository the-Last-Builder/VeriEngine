//! Auxiliary warp-collective convergence, barrier, and SMEM preservation
//! lemmas for Blackwell (`TcBackend::MmaSync`) warp steps.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Bundled warp-step change description keeping all frame lemmas `<= 6` args.
pub ghost struct MmaWarpFrame {
    pub pre: CtaState,
    pub post: CtaState,
    pub g: TcCtaGhost,
    pub g2: TcCtaGhost,
    pub gw: int,
    pub pc: nat,
    pub read_rows: Option<Set<int>>,
    pub read_in_q: bool,
}

/// Converged warp lanes in Blackwell share identical `iter` and `warp_branch_history`.
pub proof fn lemma_mma_warp_converged_iter(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, gw: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, st, g),
        tc_mma_local_inv(ctx, st, g),
        0 <= gw < 4,
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] st.threads[32 * gw + lane]).pc == st.threads[32 * gw].pc,
    ensures
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] g.th[32 * gw + lane]).iter == g.th[32 * gw].iter,
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] st.warp_branch_history[32 * gw + lane])
                == st.warp_branch_history[32 * gw],
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_mma_local_inv);
    reveal(mma_global_inv);
    let leader = 32 * gw;
    let pc = st.threads[leader].pc;
    let it0 = g.th[leader].iter;
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] g.th[leader + lane]).iter
        == it0 by {
        assert(st.threads[leader + lane].pc == pc);
        assert(mma_effective_iter(ctx.plan.pcs, g.th[leader + lane].iter, pc) == mma_effective_iter(
            ctx.plan.pcs,
            it0,
            pc,
        ));
    }
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] st.warp_branch_history[leader
        + lane]) == st.warp_branch_history[leader] by {
        assert(st.threads[leader + lane].pc == pc && st.threads[leader].pc == pc);
        assert(g.th[leader + lane].iter == it0);
        assert(st.warp_branch_history[leader + lane] == tc_hist_of(
            ctx,
            it0,
            pc,
            CollectiveScope::Warp,
        ));
        assert(st.warp_branch_history[leader] == tc_hist_of(ctx, it0, pc, CollectiveScope::Warp));
    }
}

/// Preserve `tc_inv_barriers` under a warp-join update of `vclock` / `tma_acquired`.
#[verifier::rlimit(30)]
pub proof fn lemma_mma_warp_barriers_ok(ctx: TcCtaCtx, f: MmaWarpFrame)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, f.pre, f.g),
        tc_inv_barriers(ctx, f.pre, f.g),
        0 <= f.gw < 4,
        mma_in_s1(ctx.plan.pcs, f.pc) || (mma_in_s2(ctx.plan.pcs, f.pc) && f.pc
            < ctx.plan.pcs.arrive_ce_pc as nat),
        f.g2.q_phase == f.g.q_phase && f.g2.slots == f.g.slots && f.g2.th.len() == 128,
        f.pre.threads.len() == 128 && f.post.threads.len() == 128 && f.g.th.len() == 128,
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] f.pre.threads[32 * f.gw + lane]).pc == f.pc
                && f.post.threads[32 * f.gw + lane].pc == f.pc + 1,
        forall|u: int|
            0 <= u < 128 && !(32 * f.gw <= u < 32 * f.gw + 32) ==> (#[trigger] f.post.threads[u])
                == f.pre.threads[u] && f.g2.th[u] == f.g.th[u],
        forall|lane: int|
            0 <= lane < 32 ==> {
                (#[trigger] f.g2.th[32 * f.gw + lane]).q_waited == f.g.th[32 * f.gw + lane].q_waited
                    && f.g2.th[32 * f.gw + lane].slot_laps == f.g.th[32 * f.gw + lane].slot_laps
                    && f.g2.th[32 * f.gw + lane].empty_laps == f.g.th[32 * f.gw + lane].empty_laps
            },
        f.post.barriers == f.pre.barriers && f.post.barrier_init_owner == f.pre.barrier_init_owner
            && f.post.barrier_released == f.pre.barrier_released && f.post.barrier_release_clock
            == f.pre.barrier_release_clock && f.post.barrier_phase_vclock
            == f.pre.barrier_phase_vclock && f.post.barrier_phase_tma == f.pre.barrier_phase_tma
            && f.post.consumer_cursor == f.pre.consumer_cursor && f.post.pending_loads
            == f.pre.pending_loads,
        ({
            let leader = 32 * f.gw;
            let vc_w = vclock_join_range(f.pre.vclock, leader, leader + 32, 128);
            let acq_w = tma_acq_join_range(f.pre.tma_acquired, leader, leader + 32);
            let vc_after = vc_w.update(leader, vc_w[leader] + 1);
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
        }),
    ensures
        tc_inv_barriers(ctx, f.post, f.g2),
        forall|t: int, u: int|
            0 <= t < 128 && 0 <= u < 128 ==> f.post.vclock[t][u] >= f.pre.vclock[t][u],
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_barriers);
    let leader = 32 * f.gw;
    lemma_vclock_join_ge(f.pre.vclock, leader, leader + 32, 128, leader, leader);
    assert(f.post.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat <==> f.pre.threads[0].pc > (
    ctx.plan.pcs.bar0_pc - 2) as nat) by {
        if f.gw == 0 {
            assert(f.pre.threads[32 * f.gw + 0].pc == f.pc);
        } else {
            assert(f.post.threads[0] == f.pre.threads[0]);
        }
    }
    assert forall|t: int, u: int| 0 <= t < 128 && 0 <= u < 128 implies f.post.vclock[t][u]
        >= f.pre.vclock[t][u] by {
        if leader <= t < leader + 32 {
            lemma_vclock_join_ge(f.pre.vclock, leader, leader + 32, 128, t, u);
        }
    }
    assert forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        si < ctx.geo().stages implies match f.g2.slots[si as int] {
        TcSlotPhase::Filling { ep, .. } if ep > 0 => (forall|u: int|
            0 <= u < 128 ==> f.post.vclock[0][u] >= f.post.barrier_phase_vclock[(
                ctx.empty_bar_addr(si),
                (ep - 1) as nat,
            )][u]) && tma_has_acquired(
            f.post.tma_acquired[0],
            ctx.full_bar_addr(si),
            (ep - 1) as nat,
        ),
        _ => true,
    } by {
        assert(ctx.full_bar_addr(si) == ctx.full_bar_addr(0) + 8 * (si as int));
        match f.g2.slots[si as int] {
            TcSlotPhase::Filling { ep, .. } if ep > 0 => {
                if f.gw == 0 {
                    lemma_tma_acq_join_ge(
                        f.pre.tma_acquired,
                        0,
                        32,
                        0,
                        ctx.full_bar_addr(si),
                        (ep - 1) as nat,
                    );
                }
            },
            _ => {},
        }
    }
    assert forall|t: int| 0 <= t < 128 implies {
        let gt = #[trigger] f.g2.th[t];
        let qb = ctx.q_bar_addr();
        &&& (f.post.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(
            f.post,
            t,
            qb,
        ) && (forall|si: nat|
            si < ctx.geo().stages ==> barrier_visible_to(
                f.post,
                t,
                #[trigger] ctx.full_bar_addr(si),
            ) && barrier_visible_to(f.post, t, ctx.empty_bar_addr(si))))
        &&& (gt.q_waited ==> f.post.consumer_cursor[t].get(qb) == Some(1nat) && tma_has_acquired(
            f.post.tma_acquired[t],
            qb,
            0nat,
        ))
        &&& (!gt.q_waited ==> !f.post.consumer_cursor[t].dom().contains(qb))
        &&& (forall|si: nat|
            si < ctx.geo().stages ==> {
                let fm = #[trigger] ctx.full_bar_addr(si);
                let lap = gt.slot_laps[si as int];
                &&& (lap == 0 ==> !f.post.consumer_cursor[t].dom().contains(fm))
                &&& (lap > 0 ==> f.post.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(
                    f.post.tma_acquired[t],
                    fm,
                    (lap - 1) as nat,
                ))
            })
        &&& (t == 0 ==> forall|si: nat|
            si < ctx.geo().stages ==> {
                let em = #[trigger] ctx.empty_bar_addr(si);
                let lap = gt.empty_laps[si as int];
                &&& (lap == 0 ==> !f.post.consumer_cursor[0].dom().contains(em))
                &&& (lap > 0 ==> f.post.consumer_cursor[0].get(em) == Some(lap))
            })
    } by {
        assert(f.g.th[t].iter <= ctx.num_iters() && f.pre.threads[t].pc < ctx.lines().len());
        if leader <= t < leader + 32 {
            let lane = t - leader;
            assert(f.pre.threads[32 * f.gw + lane].pc == f.pc);
            assert(f.g2.th[32 * f.gw + lane].q_waited == f.g.th[32 * f.gw + lane].q_waited);
            assert(barrier_visible_to(f.pre, t, ctx.q_bar_addr()));
            let qow = f.pre.barrier_init_owner[ctx.q_bar_addr()] as int;
            assert(0 <= qow < 128 && f.post.vclock[t].len() == 128 && f.post.vclock[t][qow]
                >= f.pre.vclock[t][qow]);
            assert forall|si: nat| si < ctx.geo().stages implies barrier_visible_to(
                f.post,
                t,
                #[trigger] ctx.full_bar_addr(si),
            ) && barrier_visible_to(f.post, t, ctx.empty_bar_addr(si)) by {
                let fm = ctx.full_bar_addr(si);
                let em = ctx.empty_bar_addr(si);
                assert(barrier_visible_to(f.pre, t, fm) && barrier_visible_to(f.pre, t, em));
                let fow = f.pre.barrier_init_owner[fm] as int;
                let eow = f.pre.barrier_init_owner[em] as int;
                assert(0 <= fow < 128 && f.post.vclock[t][fow] >= f.pre.vclock[t][fow]);
                assert(0 <= eow < 128 && f.post.vclock[t][eow] >= f.pre.vclock[t][eow]);
            }
            if f.g.th[t].q_waited {
                lemma_tma_acq_join_ge(
                    f.pre.tma_acquired,
                    leader,
                    leader + 32,
                    t,
                    ctx.q_bar_addr(),
                    0nat,
                );
            }
            assert forall|si: nat| si < ctx.geo().stages implies {
                let fm = #[trigger] ctx.full_bar_addr(si);
                let lap = f.g2.th[t].slot_laps[si as int];
                lap > 0 ==> tma_has_acquired(f.post.tma_acquired[t], fm, (lap - 1) as nat)
            } by {
                let fm = ctx.full_bar_addr(si);
                let lap = f.g2.th[t].slot_laps[si as int];
                assert(f.g.th[t].slot_laps[si as int] == lap);
                if lap > 0 {
                    assert(tma_has_acquired(f.pre.tma_acquired[t], fm, (lap - 1) as nat));
                    lemma_tma_acq_join_ge(
                        f.pre.tma_acquired,
                        leader,
                        leader + 32,
                        t,
                        fm,
                        (lap - 1) as nat,
                    );
                }
            }
        } else {
            assert(f.post.threads[t] == f.pre.threads[t]);
        }
    }
}

} // verus!
