//! Consumer `full[si]` and producer `empty[si]` `MbarrierWaitParity` preservation
//! lemmas (split from `cta_tma_wait.rs` to stay cleanly `<= 500` LOC).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_tma_wait::*;
use super::plan_extract::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Both polls occur after the loop branch and before either transpose barrier.
#[verifier::rlimit(20)]
pub(super) proof fn lemma_wait_pcs(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ctx.plan.pcs.loop_body_pc == ctx.plan.pcs.loop_hdr_pc + 3,
        ctx.plan.pcs.loop_exit_pc < ctx.lines().len(),
        ctx.plan.pcs.stage1_pc == ctx.plan.pcs.wait_full_pc + 9,
        ctx.geo().backend == TcBackend::Wgmma ==> {
            &&& ctx.plan.pcs.stage1_pc < ctx.plan.lp.vt_start_pc
            &&& (ctx.geo().n_wgs == 2 ==> ctx.plan.pcs.stage1_pc
                < ctx.plan.lp.vt_bar_pre_pc->Some_0)
        },
{
    lemma_prologue_geo_facts(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(tc_mma_loop_valid);
    reveal(tc_wgmma_loop_valid);
    reveal(wgmma_vt_block_valid);
    reveal(super::plan_loop_shared::tc_loop_bounds_valid);
}

/// Preserve clauses 1..5 across consumer `MbarrierWaitParity(full[si], ep%2, loop_p)` at `wait_full_pc + 4`.
pub proof fn lemma_kv_wait_full_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
    ready: bool,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads(),
        pre.threads[t].pc == (ctx.plan.pcs.wait_full_pc + 4) as nat && g.th[t].iter
            < ctx.num_iters(),
        (pre.threads[t].pc as int) < ctx.lines().len()
            && ctx.lines()[pre.threads[t].pc as int] is Inst
            && ctx.lines()[pre.threads[t].pc as int]->Inst_inst is MbarrierWaitParity
            && ctx.lines()[pre.threads[t].pc as int]->Inst_inst->MbarrierWaitParity_pred
            == ctx.plan.lp.loop_p,
        ({
            let stages = ctx.geo().stages as nat;
            let si = tc_c_slot(stages, g.th[t].iter);
            let ep = g.th[t].iter / stages;
            let fm = ctx.full_bar_addr(si);
            &&& g.th[t].slot_laps[si as int] == ep
            &&& (ready ==> phase::parity_passes(pre.barriers[fm], (ep % 2) as int)
                && pre.barriers[ctx.empty_bar_addr(si)].generation == ep)
            &&& post == mbar_wait_post(
                pre,
                t,
                pre.threads[t],
                ctx.plan.lp.loop_p,
                fm,
                pre.barriers[fm],
                ep,
                false,
                ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
                ready,
            )
        }),
        (ctx.plan.lp.loop_p.id as int) < pre.threads[t].p.len(),
    ensures
        ({
            let stages = ctx.geo().stages as nat;
            let si = tc_c_slot(stages, g.th[t].iter);
            let ep = g.th[t].iter / stages;
            let gt2 = TcThreadGhost {
                slot_laps: g.th[t].slot_laps.update(si as int, ep + 1),
                ..g.th[t]
            };
            &&& g2 == (if ready {
                TcCtaGhost { th: g.th.update(t, gt2), ..g }
            } else {
                g
            })
            &&& (ready ==> g.slots[si as int] is Readable && g.slots[si as int]->Readable_ep == ep
                && g.slots[si as int]->Readable_iter == g.th[t].iter)
        }),
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2),
        tc_inv_pending(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_wait_pcs(ctx);
    lemma_bar_addrs_disjoint(ctx);
    let stages = ctx.geo().stages as nat;
    let si = tc_c_slot(stages, g.th[t].iter);
    let ep = g.th[t].iter / stages;
    let fm = ctx.full_bar_addr(si);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == stages && spec_state_well_formed(pre.threads[t]) && spec_state_reg_counts_match(
        pre.threads[t],
        &ctx.p,
    )) by {
        reveal(tc_inv_shapes);
    }
    assert(pre.barriers.dom().contains(fm) && tc_bar_slot_ok(ctx, pre, g, si) && tc_bar_thread_ok(
        ctx,
        pre,
        g,
        t,
    )) by {
        reveal(tc_inv_barriers);
        assert(tc_bar_slot_ok(ctx, pre, g, si) && tc_bar_thread_ok(ctx, pre, g, t));
    }
    assert(g.th[t].slot_laps.len() == stages) by {
        reveal(tc_inv_shapes);
    }
    assert(si < stages) by {
        vstd::arithmetic::div_mod::lemma_mod_bound(g.th[t].iter as int, stages as int);
    }
    let gt2 = TcThreadGhost { slot_laps: g.th[t].slot_laps.update(si as int, ep + 1), ..g.th[t] };
    let g2 = if ready {
        TcCtaGhost { th: g.th.update(t, gt2), ..g }
    } else {
        g
    };
    assert(spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
        post.threads[t],
        &ctx.p,
    ) && post.threads[t].mem == pre.threads[t].mem);
    if !ready {
        assert(tc_inv_shapes(ctx, post, g2)) by {
            reveal(tc_inv_shapes);
        }
        lemma_tc_barriers_cong(ctx, pre, post, g, g2);
        lemma_tc_smem_cong(ctx, pre, post, g, g2);
        lemma_tc_pending_cong(ctx, pre, post, g, g2);
        lemma_tc_events_cong(ctx, pre, post, g, g2);
    } else {
        let slot = g.slots[si as int];
        // The empty barrier identifies the slot epoch even after the full barrier advances.
        assert(pre.barriers[ctx.empty_bar_addr(si)].generation == ep);
        assert(slot is Readable && slot->Readable_ep == ep);
        let it = slot->Readable_iter;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(it as int, stages as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(g.th[t].iter as int, stages as int);
        assert(it == g.th[t].iter);
        lemma_mbar_wait_post_props(ctx, pre, post, t, fm, ep);
        assert(tc_inv_shapes(ctx, post, g2)) by {
            reveal(tc_inv_shapes);
        }
        assert(tc_bar_thread_ok(ctx, post, g2, t)) by {
            assert(barrier_visible_to(pre, t, ctx.q_bar_addr()) && barrier_visible_to(
                post,
                t,
                ctx.q_bar_addr(),
            ));
            assert forall|sj: nat|
                #![trigger ctx.full_bar_addr(sj)]
                sj < stages implies barrier_visible_to(post, t, ctx.full_bar_addr(sj))
                && barrier_visible_to(post, t, ctx.empty_bar_addr(sj)) by {
                assert(barrier_visible_to(pre, t, ctx.full_bar_addr(sj)) && barrier_visible_to(
                    pre,
                    t,
                    ctx.empty_bar_addr(sj),
                ));
            }
            assert forall|sj: nat| #![trigger ctx.full_bar_addr(sj)] sj < stages implies {
                let fmj = ctx.full_bar_addr(sj);
                let lap = g2.th[t].slot_laps[sj as int];
                &&& (lap == 0 ==> !post.consumer_cursor[t].dom().contains(fmj))
                &&& (lap > 0 ==> post.consumer_cursor[t].get(fmj) == Some(lap) && tma_has_acquired(
                    post.tma_acquired[t],
                    fmj,
                    (lap - 1) as nat,
                ) && (post.barriers.dom().contains(fmj) && post.barriers[fmj].generation == lap
                    ==> post.barriers[fmj].observed))
            } by {
                if sj != si {
                    assert(ctx.full_bar_addr(sj) != fm);
                }
            }
            if t == 0 {
                assert forall|sj: nat| #![trigger ctx.empty_bar_addr(sj)] sj < stages implies {
                    let emj = ctx.empty_bar_addr(sj);
                    let lap = g2.th[0].empty_laps[sj as int];
                    &&& (lap == 0 ==> !post.consumer_cursor[0].dom().contains(emj))
                    &&& (lap > 0 ==> post.consumer_cursor[0].get(emj) == Some(lap))
                } by {
                    assert(ctx.empty_bar_addr(sj) != fm);
                }
            }
        }
        lemma_wait_barriers_update(ctx, pre, post, g, g2, t);
        lemma_wait_smem_monotone(ctx, pre, post, g, g2, t);
        lemma_tc_pending_cong(ctx, pre, post, g, g2);
        lemma_tc_events_cong(ctx, pre, post, g, g2);
    }
    g2
}

/// Preserve clauses 1..5 across producer `MbarrierWaitParity(empty[si], p_par, loop_p)` at `loop_body_pc + 7`.
pub proof fn lemma_kv_wait_empty_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    ready: bool,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        pre.threads[0].pc == (ctx.plan.pcs.loop_body_pc + 7) as nat,
        (pre.threads[0].pc as int) < ctx.lines().len()
            && ctx.lines()[pre.threads[0].pc as int] is Inst
            && ctx.lines()[pre.threads[0].pc as int]->Inst_inst is MbarrierWaitParity
            && ctx.lines()[pre.threads[0].pc as int]->Inst_inst->MbarrierWaitParity_pred
            == ctx.plan.lp.loop_p,
        ({
            let stages = ctx.geo().stages as nat;
            let p_iter = (g.th[0].iter + stages - 1) as nat;
            let si = tc_c_slot(stages, p_iter);
            let ep = p_iter / stages;
            let em = ctx.empty_bar_addr(si);
            let cursor = if ep == 0 {
                0nat
            } else {
                (ep - 1) as nat
            };
            let bit = ((ep + 1) % 2) as int;
            let init_empty = ep == 0;
            &&& p_iter < ctx.num_iters()
            &&& g.th[0].empty_laps[si as int] == cursor
            &&& (ep == 0 ==> g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 }))
            &&& (ready ==> phase::parity_passes(pre.barriers[em], bit))
            &&& post == mbar_wait_post(
                pre,
                0,
                pre.threads[0],
                ctx.plan.lp.loop_p,
                em,
                pre.barriers[em],
                cursor,
                init_empty,
                ctx.lines()[pre.threads[0].pc as int]->Inst_inst,
                ready,
            )
        }),
        (ctx.plan.lp.loop_p.id as int) < pre.threads[0].p.len(),
    ensures
        ({
            let stages = ctx.geo().stages as nat;
            let p_iter = (g.th[0].iter + stages - 1) as nat;
            let si = tc_c_slot(stages, p_iter);
            let ep = p_iter / stages;
            let em = ctx.empty_bar_addr(si);
            let fm = ctx.full_bar_addr(si);
            let gt2 = TcThreadGhost {
                empty_laps: g.th[0].empty_laps.update(si as int, ep),
                ..g.th[0]
            };
            &&& g2 == (if ready && ep > 0 {
                TcCtaGhost { th: g.th.update(0, gt2), ..g }
            } else {
                g
            })
            &&& (ready && ep > 0 && g.slots[si as int] == (TcSlotPhase::Empty { ep })
                ==> post.barriers[em].observed && post.barrier_phase_vclock.dom().contains(
                (em, (ep - 1) as nat),
            ) && (forall|u: int|
                0 <= u < ctx.n_threads() ==> post.vclock[0][u] >= post.barrier_phase_vclock[(
                    em,
                    (ep - 1) as nat,
                )][u]) && tma_has_acquired(post.tma_acquired[0], fm, (ep - 1) as nat))
        }),
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2),
        tc_inv_pending(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_wait_pcs(ctx);
    lemma_bar_addrs_disjoint(ctx);
    let stages = ctx.geo().stages as nat;
    let p_iter = (g.th[0].iter + stages - 1) as nat;
    let si = tc_c_slot(stages, p_iter);
    let ep = p_iter / stages;
    let em = ctx.empty_bar_addr(si);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == stages && spec_state_well_formed(pre.threads[0]) && spec_state_reg_counts_match(
        pre.threads[0],
        &ctx.p,
    )) by {
        reveal(tc_inv_shapes);
    }
    assert(pre.barriers.dom().contains(em) && tc_bar_slot_ok(ctx, pre, g, si) && tc_bar_thread_ok(
        ctx,
        pre,
        g,
        0,
    )) by {
        reveal(tc_inv_barriers);
        assert(tc_bar_slot_ok(ctx, pre, g, si) && tc_bar_thread_ok(ctx, pre, g, 0));
    }
    assert(g.th[0].empty_laps.len() == stages) by {
        reveal(tc_inv_shapes);
    }
    assert(si < stages) by {
        vstd::arithmetic::div_mod::lemma_mod_bound(p_iter as int, stages as int);
    }
    let gt2 = TcThreadGhost { empty_laps: g.th[0].empty_laps.update(si as int, ep), ..g.th[0] };
    let g2 = if ready && ep > 0 {
        TcCtaGhost { th: g.th.update(0, gt2), ..g }
    } else {
        g
    };
    assert(spec_state_well_formed(post.threads[0]) && spec_state_reg_counts_match(
        post.threads[0],
        &ctx.p,
    ) && post.threads[0].mem == pre.threads[0].mem);
    if !ready || ep == 0 {
        assert(tc_inv_shapes(ctx, post, g2)) by {
            reveal(tc_inv_shapes);
        }
        lemma_tc_barriers_cong(ctx, pre, post, g, g2);
        lemma_tc_smem_cong(ctx, pre, post, g, g2);
        lemma_tc_pending_cong(ctx, pre, post, g, g2);
        lemma_tc_events_cong(ctx, pre, post, g, g2);
    } else {
        let cursor = (ep - 1) as nat;
        assert(cursor + 1 == ep);
        lemma_mbar_wait_post_props(ctx, pre, post, 0, em, cursor);
        assert(tc_inv_shapes(ctx, post, g2)) by {
            reveal(tc_inv_shapes);
        }
        assert(tc_bar_thread_ok(ctx, post, g2, 0)) by {
            assert(barrier_visible_to(pre, 0, ctx.q_bar_addr()) && barrier_visible_to(
                post,
                0,
                ctx.q_bar_addr(),
            ));
            assert forall|sj: nat|
                #![trigger ctx.full_bar_addr(sj)]
                sj < stages implies barrier_visible_to(post, 0, ctx.full_bar_addr(sj))
                && barrier_visible_to(post, 0, ctx.empty_bar_addr(sj)) by {
                assert(barrier_visible_to(pre, 0, ctx.full_bar_addr(sj)) && barrier_visible_to(
                    pre,
                    0,
                    ctx.empty_bar_addr(sj),
                ));
            }
            assert forall|sj: nat| #![trigger ctx.full_bar_addr(sj)] sj < stages implies {
                let fmj = ctx.full_bar_addr(sj);
                let lap = g2.th[0].slot_laps[sj as int];
                &&& (lap == 0 ==> !post.consumer_cursor[0].dom().contains(fmj))
                &&& (lap > 0 ==> post.consumer_cursor[0].get(fmj) == Some(lap) && tma_has_acquired(
                    post.tma_acquired[0],
                    fmj,
                    (lap - 1) as nat,
                ) && (post.barriers.dom().contains(fmj) && post.barriers[fmj].generation == lap
                    ==> post.barriers[fmj].observed))
            } by {
                assert(ctx.full_bar_addr(sj) != em);
            }
            assert forall|sj: nat| #![trigger ctx.empty_bar_addr(sj)] sj < stages implies {
                let emj = ctx.empty_bar_addr(sj);
                let lap = g2.th[0].empty_laps[sj as int];
                &&& (lap == 0 ==> !post.consumer_cursor[0].dom().contains(emj))
                &&& (lap > 0 ==> post.consumer_cursor[0].get(emj) == Some(lap))
            } by {
                if sj != si {
                    assert(ctx.empty_bar_addr(sj) != em);
                }
            }
        }
        lemma_wait_barriers_update(ctx, pre, post, g, g2, 0);
        lemma_wait_smem_monotone(ctx, pre, post, g, g2, 0);
        lemma_tc_pending_cong(ctx, pre, post, g, g2);
        lemma_tc_events_cong(ctx, pre, post, g, g2);
    }
    g2
}

} // verus!
