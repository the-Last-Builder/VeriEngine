//! Thread and warpgroup invariants at empty barrier arrival.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_arrive::*;
use super::cta_wgmma_clocks::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_desc::*;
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

pub proof fn lemma_arrival_threads(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        hopper_arrival(ctx, pre, post, g, g2, t),
        hopper_phase_clocks(pre, ctx.n_threads()),
    ensures
        tc_inv_threads(ctx, post, g2) && tc_wgmma_local_inv(ctx, post, g2),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_past_bar0(ctx, pre, g, t);
    reveal(hopper_arrival);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.pcs.arrive_ce_pc as nat;
    let iter = g.th[t].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    let em = ctx.empty_bar_addr(cs);
    let ep = g.slots[cs as int]->Readable_ep;
    let arrived = g.slots[cs as int]->Readable_arrived;
    let last_arr = pre.barriers[em].pending == 1;
    touch(pre.barrier_phase_vclock.dom().contains((em, ep)));
    assert(pre.barriers.dom().contains(em)) by {
        reveal(tc_inv_barriers);
        touch(ctx.full_bar_addr(cs));
    }
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert(cta_state_shapes(pre, n) && cta_state_shapes(post, n) && g.slots.len() == geo.stages)
        by {
        reveal(tc_inv_shapes);
    }
    assert(cs < geo.stages && g.slots[cs as int] is Readable);
    assert forall|u: int, v: int| 0 <= u < n && 0 <= v < n implies post.vclock[u][v]
        >= pre.vclock[u][v] by {}
    assert(tc_inv_threads(ctx, post, g2)) by {
        reveal(tc_inv_threads);

        assert forall|u: int| 0 <= u < n implies {
            let upc = (#[trigger] post.threads[u]).pc;
            if upc < ctx.plan.pcs.loop_hdr_pc as nat {
                tc_th_prologue_ok(ctx, post, g2, u)
            } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
                tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
            } else {
                tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
            }
        } by {
            touch(pre.threads[u]);
            if u != t {
                if ctx.plan.pcs.stage1_pc as nat <= pre.threads[u].pc
                    < ctx.plan.pcs.arrive_ce_pc as nat {
                    let cs_u = tc_c_slot(geo.stages as nat, g.th[u].iter);
                    if cs_u == cs {
                        assert(!arrived[u] && !last_arr);
                    }
                }
            }
        }
    }
    lemma_arrival_local(ctx, pre, post, g, g2, t);
}

proof fn lemma_arrival_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        hopper_arrival(ctx, pre, post, g, g2, t),
        hopper_phase_clocks(pre, ctx.n_threads()),
    ensures
        tc_wgmma_local_inv(ctx, post, g2),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_vt_strip_lane_ok);
    hide(tc_vt_loaded_tile_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_past_bar0(ctx, pre, g, t);
    reveal(hopper_arrival);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.pcs.arrive_ce_pc as nat;
    let iter = g.th[t].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    let em = ctx.empty_bar_addr(cs);
    let ep = g.slots[cs as int]->Readable_ep;
    let arrived = g.slots[cs as int]->Readable_arrived;
    let last_arr = pre.barriers[em].pending == 1;
    touch(pre.barrier_phase_vclock.dom().contains((em, ep)));
    assert(pre.barriers.dom().contains(em)) by {
        reveal(tc_inv_barriers);
        touch(ctx.full_bar_addr(cs));
    }
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert(cta_state_shapes(pre, n) && cta_state_shapes(post, n) && g.slots.len() == geo.stages)
        by {
        reveal(tc_inv_shapes);
    }
    assert(cs < geo.stages && g.slots[cs as int] is Readable);
    assert forall|u: int, v: int| 0 <= u < n && 0 <= v < n implies post.vclock[u][v]
        >= pre.vclock[u][v] by {}
    reveal(tc_wgmma_local_inv);
    assert(tc_hopper_global_ok(ctx, post, g2)) by {
        assert(g.q_phase is Ready) by {
            reveal(tc_inv_threads);
            assert(tc_th_persist_ok(ctx, pre, g, t));
        }
        touch(post.threads[t]);
        assert forall|si: nat|
            si < geo.stages && (
            #[trigger] g2.slots[si as int]) is Readable implies post.barriers[ctx.empty_bar_addr(
            si,
        )].observed by {
            touch(g.slots[si as int]);
        }
    }
    assert(tc_hopper_vt_ok(ctx, post, g2)) by {
        touch(pre.threads[t]);
        touch(pre.threads[0]);
        touch(post.threads[0]);
    }
    let pcs = ctx.plan.pcs;
    let n_s = (4 * geo.d_halves) as nat;
    let wgc = tc_wgmma_ops_per_iter(geo);
    assert forall|wg: int| 0 <= wg < geo.n_wgs as int implies #[trigger] tc_hopper_wg_ok(
        ctx,
        post,
        g2,
        wg,
    ) by {
        let leader = 128 * wg;
        assert(tc_hopper_wg_ok(ctx, pre, g, wg));
        touch(pre.threads[leader + 0]);
        touch(post.threads[leader + 0]);
        let epoch = tc_wg_epoch_of(ctx, g.th[leader].iter, pre.threads[leader].pc);
        let sub = epoch % wgc;
        assert(tc_wg_epoch_of(ctx, g2.th[leader].iter, post.threads[leader].pc) == epoch);
        assert forall|lt: int| #![trigger post.threads[leader + lt]] 0 <= lt < 128 implies {
            let u = leader + lt;
            let p = post.threads[u].pc;
            &&& tc_wg_epoch_of(ctx, g2.th[u].iter, p) == epoch
            &&& (pcs.stage1_pc <= p <= s1_commit_pc(ctx) ==> tc_s1_desc_regs_ok(ctx, post, g2, u))
            &&& (p == pc ==> match g2.slots[tc_c_slot(geo.stages as nat, g2.th[u].iter) as int] {
                TcSlotPhase::Readable { iter: sit, arrived: ar, .. } => sit == g2.th[u].iter
                    && !ar[u],
                _ => false,
            })
            &&& (pcs.stage2_pc <= p < pcs.advance_pc ==> tc_hopper_s2_entry_ok(ctx, post, g2, u))
        } by {
            let u = leader + lt;
            touch(pre.threads[leader + lt]);
            if post.threads[u].pc == pc && tc_c_slot(geo.stages as nat, g2.th[u].iter) == cs {
                assert(!arrived[u] && !last_arr);
            }
            if pcs.stage1_pc <= post.threads[u].pc <= s1_commit_pc(ctx) {
                lemma_s1_desc_regs_eq(ctx, pre, post, g, g2, u);
            }
            if pcs.stage2_pc <= post.threads[u].pc < pcs.advance_pc {
                lemma_wg_other_s2_entry(ctx, pre, post, g, g2, (wg, lt));
            }
        }
        if wg == t / 128 {
            touch(pre.threads[leader + (t - leader)]);
            assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int))
                by (nonlinear_arith);
            lemma_mod_multiples_vanish(iter as int, (n_s + 3) as int, wgc as int);
            lemma_small_mod(n_s + 3, wgc);
            assert(sub == n_s + 3);
        }
        lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg, (sub - 1) as nat, false));
        lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg, n_s, true));
        lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg, (sub - n_s - 4) as nat, false));
        lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg, 4nat, true));
    }
}

/// Consumer cursors are stable when only the barrier state or publication changes.
pub(super) proof fn lemma_barrier_cursors(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
)
    requires
        tc_inv_barriers(ctx, pre, g),
        post.consumer_cursor == pre.consumer_cursor && post.tma_acquired == pre.tma_acquired,
        forall|u: int|
            0 <= u < ctx.n_threads() && (#[trigger] post.threads[u]).pc > ctx.plan.pcs.bar0_pc
                ==> pre.threads[u].pc > ctx.plan.pcs.bar0_pc,
        forall|u: int, mb: int|
            0 <= u < ctx.n_threads() && barrier_visible_to(pre, u, mb)
                ==> #[trigger] barrier_visible_to(post, u, mb),
    ensures
        ({
            let qb = ctx.q_bar_addr();
            let n = ctx.n_threads();
            let geo = ctx.geo();
            forall|t: int|
                #![trigger g.th[t]]
                #![trigger post.threads[t]]
                0 <= t < n ==> {
                    let gt = g.th[t];
                    &&& (post.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(
                        post,
                        t,
                        qb,
                    ) && (forall|si: nat|
                        si < geo.stages ==> barrier_visible_to(
                            post,
                            t,
                            #[trigger] ctx.full_bar_addr(si),
                        ) && barrier_visible_to(post, t, ctx.empty_bar_addr(si))))
                    &&& (gt.q_waited ==> post.consumer_cursor[t].get(qb) == Some(1nat)
                        && tma_has_acquired(post.tma_acquired[t], qb, 0nat))
                    &&& (!gt.q_waited ==> !post.consumer_cursor[t].dom().contains(qb))
                    &&& (forall|si: nat|
                        si < geo.stages ==> {
                            let fm = #[trigger] ctx.full_bar_addr(si);
                            let lap = gt.slot_laps[si as int];
                            &&& (lap == 0 ==> !post.consumer_cursor[t].dom().contains(fm))
                            &&& (lap > 0 ==> post.consumer_cursor[t].get(fm) == Some(lap)
                                && tma_has_acquired(post.tma_acquired[t], fm, (lap - 1) as nat))
                        })
                    &&& (t == 0 ==> forall|si: nat|
                        si < geo.stages ==> {
                            let em = #[trigger] ctx.empty_bar_addr(si);
                            let lap = gt.empty_laps[si as int];
                            &&& (lap == 0 ==> !post.consumer_cursor[0].dom().contains(em))
                            &&& (lap > 0 ==> post.consumer_cursor[0].get(em) == Some(lap))
                        })
                }
        }),
{
    hide(barrier_visible_to);
    hide(tma_has_acquired);
    hide(tc_pending_rem);
    reveal(tc_inv_barriers);
    let qb = ctx.q_bar_addr();
    let n = ctx.n_threads();
    let geo = ctx.geo();
    assert forall|t: int| #![trigger g.th[t]] #![trigger post.threads[t]] 0 <= t < n implies {
        let gt = g.th[t];
        &&& (post.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(post, t, qb)
            && (forall|si: nat|
            si < geo.stages ==> barrier_visible_to(post, t, #[trigger] ctx.full_bar_addr(si))
                && barrier_visible_to(post, t, ctx.empty_bar_addr(si))))
        &&& (gt.q_waited ==> post.consumer_cursor[t].get(qb) == Some(1nat) && tma_has_acquired(
            post.tma_acquired[t],
            qb,
            0nat,
        ))
        &&& (!gt.q_waited ==> !post.consumer_cursor[t].dom().contains(qb))
        &&& (forall|si: nat|
            si < geo.stages ==> {
                let fm = #[trigger] ctx.full_bar_addr(si);
                let lap = gt.slot_laps[si as int];
                &&& (lap == 0 ==> !post.consumer_cursor[t].dom().contains(fm))
                &&& (lap > 0 ==> post.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(
                    post.tma_acquired[t],
                    fm,
                    (lap - 1) as nat,
                ))
            })
        &&& (t == 0 ==> forall|si: nat|
            si < geo.stages ==> {
                let em = #[trigger] ctx.empty_bar_addr(si);
                let lap = gt.empty_laps[si as int];
                &&& (lap == 0 ==> !post.consumer_cursor[0].dom().contains(em))
                &&& (lap > 0 ==> post.consumer_cursor[0].get(em) == Some(lap))
            })
    } by {
        touch(g.th[t]);
        touch(post.threads[t]);
        if post.threads[t].pc > ctx.plan.pcs.bar0_pc {
            assert(barrier_visible_to(pre, t, qb));
        }
        assert forall|si: nat| si < geo.stages implies {
            let fm = #[trigger] ctx.full_bar_addr(si);
            let em = ctx.empty_bar_addr(si);
            let lap = g.th[t].slot_laps[si as int];
            &&& (post.threads[t].pc > ctx.plan.pcs.bar0_pc ==> barrier_visible_to(post, t, fm)
                && barrier_visible_to(post, t, em))
            &&& (lap == 0 ==> !post.consumer_cursor[t].dom().contains(fm))
            &&& (lap > 0 ==> post.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(
                post.tma_acquired[t],
                fm,
                (lap - 1) as nat,
            ))
        } by {
            touch(ctx.full_bar_addr(si));
            if post.threads[t].pc > ctx.plan.pcs.bar0_pc {
                assert(barrier_visible_to(pre, t, ctx.full_bar_addr(si)) && barrier_visible_to(
                    pre,
                    t,
                    ctx.empty_bar_addr(si),
                ));
            }
        }
        if t == 0 {
            assert forall|si: nat| si < geo.stages implies {
                let em = #[trigger] ctx.empty_bar_addr(si);
                let lap = g.th[0].empty_laps[si as int];
                (lap == 0 ==> !post.consumer_cursor[0].dom().contains(em)) && (lap > 0
                    ==> post.consumer_cursor[0].get(em) == Some(lap))
            } by {
                touch(ctx.empty_bar_addr(si));
            }
        }
    }
}

} // verus!
