//! WGMMA fence and commit preservation.
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgPlan};
use super::cons_frame_epi::*;
use super::cons_frame_inv::*;
use super::cons_frame_slots::*;
use super::cons_helpers::*;
use super::cons_inv_intro::*;
use super::cons_wgmma_sync::*;
use super::wgmma_queue::*;
use super::wgmma_reg_model::*;
use super::wgmma_sync_model::*;
use crate::concurrency::reg_budget::*;
use crate::tiled::pipeline::cta_inv::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Isolated `wg_cons_inv` proof for `WgmmaFence` (separated from `lemma_wg_model_fence`).
proof fn lemma_cons_wgmma_fence_cons(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    wg: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cons_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        cta_state_shapes(pre, ctx.n_threads()),
        cta_state_shapes(post, ctx.n_threads()),
        ({
            let leader = 128 * wg;
            let spc = plan.pcs.cons_wgmma_fence_pc as nat;
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group
                == pre.next_wgmma_group
            &&& post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            &&& post.barriers == pre.barriers && post.consumer_cursor == pre.consumer_cursor
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence.update(wg, true)
            &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f.update(wg, Set::empty())
            &&& (forall|t: int|
                leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc)
            &&& (forall|t: int|
                0 <= t < ctx.n_threads() ==> post.threads[t] == (if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], spc + 1)
                } else {
                    pre.threads[t]
                }))
            &&& (forall|u: int, mb: int|
                0 <= u < ctx.n_threads() && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                    ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                    >= pre.tma_acquired[u][mb])
        }),
    ensures
        wg_cons_inv(ctx, plan, post, g),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let cwg0 = wg - 1;
    let leader = 128 * wg;
    let spc = pcs.cons_wgmma_fence_pc as nat;
    assert(pre.wgmma_seen_fence.len() == lay.n_wgs() && pre.wgmma_unfenced_f.len() == lay.n_wgs()
        && g.cons_iter.len() == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat
        && g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len() == lay.cons_threads()
        && (forall|ct: int|
        0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc())) by {
        reveal(wg_cons_inv);
    }
    assert(plan.sym_at@[spc as int + 1] == plan.sym_at@[spc as int] && pcs.cons_wgmma_pcs@[0] > spc)
        by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
        let _ = pcs.cons_wgmma_pcs@[0];
    }
    assert forall|ct: int|
        #![trigger post.threads[128 + ct]]
        0 <= ct < lay.cons_threads() implies wg_cons_thread_ok(ctx, plan, post, g, ct) by {
        reveal(wg_cons_inv);
        let _ = pre.threads[128 + ct];
        if leader <= 128 + ct < leader + 128 {
            reveal(WgSymFile::matches_thread);
            reveal(expected_branch_hist);
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), g.cons_iter[ct] % (lay.stages as nat));
            assert(tma_has_acquired(
                post.tma_acquired[128 + ct],
                fm,
                g.cons_iter[ct] / (lay.stages as nat),
            ));
        }
    }
    assert forall|cwg: int|
        #![trigger g.wgmma_k[cwg]]
        0 <= cwg < lay.cons_wgs as int implies wg_cons_wg_ok(ctx, plan, post, g, cwg) by {
        if cwg != cwg0 {
            lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g, cwg);
        } else {
            lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg0);
            assert(g.cons_iter.len() == lay.cons_threads()) by {
                reveal(wg_cons_inv);
            }
            assert(post.threads[128 * wg] == post.threads[leader + 0] && post.threads[leader + 0].pc
                == spc + 1 && post.threads[128 * (1 + cwg0) + 0].pc == spc + 1 && g.wgmma_k[cwg0]
                == 0 && !g.wgmma_committed[cwg0] && post.wgmma_seen_fence[wg]
                && post.wgmma_unfenced_f[wg] == Set::<u32>::empty() && post.pending_wgmmas.filter(
                |pw: PendingWgmma| pw.warpgroup == wg as nat,
            ).len() == 0);
            assert(exists|lt: int|
                0 <= lt < 128 && pcs.cons_wgmma_fence_pc < (#[trigger] post.threads[128 * (1 + cwg0)
                    + lt]).pc <= pcs.cons_wgmma_wait_pc);
            assert forall|lt: int|
                #![trigger post.threads[128 * (1+cwg0) + lt]]
                #![trigger g.cons_iter[128*cwg0+lt]]
                0 <= lt < 128 implies wg_cons_wgmma_iter(pcs, g, post, 128 * cwg0 + lt)
                == wg_cons_wgmma_iter(pcs, g, post, 128 * cwg0) && g.cons_iter[128 * cwg0 + lt]
                == g.cons_iter[128 * cwg0] && pcs.cons_wgmma_fence_pc < post.threads[128 * (1
                + cwg0) + lt].pc <= pcs.cons_wgmma_pcs@[0] && post.threads[128 * (1 + cwg0) + lt].pc
                < pcs.cons_wgmma_wait_pc by {
                assert(wg_cons_wgmma_iter(pcs, g, pre, 128 * cwg0 + lt) == wg_cons_wgmma_iter(
                    pcs,
                    g,
                    pre,
                    128 * cwg0,
                ));
                assert(pre.threads[leader + lt].pc == spc && pre.threads[leader].pc == spc);
                assert(post.threads[leader + lt].pc == spc + 1 && 128 * (1 + cwg0) + lt == leader
                    + lt);
            }
        }
    }
    assert(forall|pi: int|
        0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup
            < lay.n_wgs()) by {
        reveal(wg_cons_inv);
    }
    lemma_wg_cons_inv_intro(ctx, plan, post, g);
}

/// Preservation of `wg_cta_inv` across Consumer WG `wg`'s `WgmmaFence`.
pub proof fn lemma_cons_wgmma_fence_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    wg: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        cta_step_warpgroup(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            pre,
            post,
            wg,
            plan.pcs.cons_wgmma_fence_pc as nat,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let leader = 128 * wg;
    let spc = plan.pcs.cons_wgmma_fence_pc as nat;
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_slots_inv(
        ctx,
        plan,
        pre,
        g,
    ) && wg_prod_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.wg_reg_done.len() == plan.layout.n_wgs()
        && g.slots.len() == plan.layout.stages as nat && (forall|t: int|
        leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader])) by {
        reveal(wg_prologue_inv);
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
        reveal(cta_step_warpgroup);
        assert forall|t: int| leader <= t < leader + 128 implies (#[trigger] pre.threads[t]).pc
            == spc && pre.wg_branch_history[t] == pre.wg_branch_history[leader] by {
            assert(pre.threads.subrange(leader, leader + 128)[t - leader] == pre.threads[t]);
        }
    }
    assert(ctx.lines()[spc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    let p_det = lemma_wg_model_fence(wg_sync_desc(ctx, wg, spc), pre);
    assert(post == p_det);
    assert(cta_threads_well_formed(post)) by {
        reveal(wg_prologue_inv);
        lemma_wg_pc_advance_wf(pre, post, ctx.n_threads());
    }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g);
    lemma_cons_frame_reg(ctx, plan, pre, post, g, g);
    lemma_cons_frame_slots_untouched(ctx, plan, pre, post, g, g);
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g);
    lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g);
    lemma_cons_wgmma_fence_cons(ctx, plan, pre, post, g, wg);
    reveal(wg_cta_inv);
}

/// Preservation of `wg_cta_inv` across Consumer WG `wg`'s `WgmmaCommitGroup`.
pub proof fn lemma_cons_wgmma_commit_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    wg: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        cta_step_warpgroup(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            pre,
            post,
            wg,
            plan.pcs.cons_commit_pc as nat,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
        g2 == (WgGhost { wgmma_committed: g.wgmma_committed.update(wg - 1, true), ..g }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let cwg0 = wg - 1;
    let leader = 128 * wg;
    let spc = pcs.cons_commit_pc as nat;
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_slots_inv(
        ctx,
        plan,
        pre,
        g,
    ) && wg_prod_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.wg_reg_done.len() == lay.n_wgs()
        && g.slots.len() == lay.stages as nat && g.cons_iter.len() == lay.cons_threads()
        && g.wgmma_k.len() == lay.cons_wgs as nat && g.wgmma_committed.len() == lay.cons_wgs as nat
        && g.acc_words.len() == lay.cons_threads() && (forall|ct: int|
        0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc()) && (
    forall|t: int|
        leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader])) by {
        reveal(wg_prologue_inv);
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
        reveal(wg_cons_inv);
        reveal(cta_step_warpgroup);
        assert forall|t: int| leader <= t < leader + 128 implies (#[trigger] pre.threads[t]).pc
            == spc && pre.wg_branch_history[t] == pre.wg_branch_history[leader] by {
            assert(pre.threads.subrange(leader, leader + 128)[t - leader] == pre.threads[t]);
        }
    }
    assert(ctx.lines()[spc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup })
        && plan.sym_at@[pcs.cons_wgmma_wait_pc as int] == plan.sym_at@[spc as int]) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    let p_det = lemma_wg_model_commit(wg_sync_desc(ctx, wg, spc), pre);
    assert(post == p_det);
    let g2 = WgGhost { wgmma_committed: g.wgmma_committed.update(cwg0, true), ..g };
    assert(cta_threads_well_formed(post)) by {
        reveal(wg_prologue_inv);
        assert(pending_wgmmas_words_bounded(post.pending_wgmmas)) by {
            assert forall|i: int, lt: int, id: u32|
                #![trigger post.pending_wgmmas[i].result_words[lt][id]]
                #![trigger post.pending_wgmmas[i].result_words[lt].dom().contains(id)]
                0 <= i < post.pending_wgmmas.len() && 0 <= lt
                    < post.pending_wgmmas[i].result_words.len()
                    && post.pending_wgmmas[i].result_words[lt].dom().contains(id) implies 0
                <= post.pending_wgmmas[i].result_words[lt][id] < 4294967296 by {
                assert(post.pending_wgmmas[i].result_words == pre.pending_wgmmas[i].result_words);
                assert(pre.pending_wgmmas[i].result_words[lt].dom().contains(id));
            }
        }
        lemma_wg_pc_advance_wf(pre, post, ctx.n_threads());
    }
    assert(forall|pi: int|
        0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup
            < lay.n_wgs()) by {
        reveal(wg_cons_inv);
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies 1 <= (
        #[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs() by {
            assert(post.pending_wgmmas[pi].warpgroup == pre.pending_wgmmas[pi].warpgroup);
        }
    }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_reg(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_slots_untouched(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g2);
    assert(wg_cons_inv(ctx, plan, post, g2)) by {
        let gid = pre.next_wgmma_group[wg];
        assert forall|cwg: int|
            #![trigger g2.wgmma_k[cwg]]
            0 <= cwg < lay.cons_wgs as int implies wg_cons_wg_ok(ctx, plan, post, g2, cwg) by {
            let wg2 = (1 + cwg) as nat;
            lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
            lemma_wg_pending_commit(pre.pending_wgmmas, wg, gid, wg2);
            reveal(wg_pending_of);
            assert(post.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(
                post.pending_wgmmas,
                wg2,
            ));
            assert(pre.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(
                pre.pending_wgmmas,
                wg2,
            ));
            if cwg != cwg0 {
                assert(post.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg2)
                    =~= pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg2));
                lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg);
            } else {
                let s0 = pre.pending_wgmmas.filter(wg_is_wg(wg as nat));
                let s1 = post.pending_wgmmas.filter(wg_is_wg(wg as nat));
                assert(pre.next_wgmma_group.len() == lay.n_wgs() && post.next_wgmma_group[wg] == gid
                    + 1 && post.pending_wgmmas.filter(|p: PendingWgmma| p.warpgroup == wg as nat)
                    =~= s1 && pre.pending_wgmmas.filter(|p: PendingWgmma| p.warpgroup == wg as nat)
                    =~= s0 && post.threads[leader + 0].pc == pcs.cons_wgmma_wait_pc);
                assert forall|pi: int| 0 <= pi < s1.len() implies ({
                    let pw = #[trigger] s1[pi];
                    pw == PendingWgmma { group_id: Some(gid), ..s0[pi] }
                }) by {
                    assert(s0[pi].group_id is None);
                }
            }
        }
        assert forall|ct: int|
            #![trigger post.threads[128 + ct]]
            0 <= ct < lay.cons_threads() implies wg_cons_thread_ok(ctx, plan, post, g2, ct) by {
            let cwg = ct / 128;
            let wg2 = (1 + cwg) as nat;
            lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
            lemma_wg_pending_commit(pre.pending_wgmmas, wg, gid, wg2);
            reveal(wg_cons_inv);
            reveal(wg_pending_of);
            let _ = pre.threads[128 + ct];
            assert(post.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(
                post.pending_wgmmas,
                wg2,
            ));
            assert(pre.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(
                pre.pending_wgmmas,
                wg2,
            ));
            assert forall|a: int| 0 <= a < lay.num_acc() implies ({
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                match wgmma_latest_pending(post.pending_wgmmas, wg2 as int, reg.id) {
                    Some(pw) => match wgmma_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id) {
                        Some(pw0) => pw.result_words == pw0.result_words && pw.result_ideals
                            == pw0.result_ideals,
                        None => false,
                    },
                    None => wgmma_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id) is None,
                }
            }) by {
                let reg = pcs.cons_acc_regs@[a];
                lemma_regf32_seq_set_contains(pcs.cons_acc_regs@, a);
                assert forall|pi: int|
                    0 <= pi < pre.pending_wgmmas.len() && (
                    #[trigger] pre.pending_wgmmas[pi]).warpgroup
                        == wg2 implies pre.pending_wgmmas[pi].d_reg_ids.contains(reg.id)
                    && post.pending_wgmmas[pi].d_reg_ids.contains(reg.id) by {
                    lemma_filter_elem_in_seq(pre.pending_wgmmas, wg_is_wg(wg2), pi);
                }
                lemma_wg_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id);
                lemma_wg_latest_pending(post.pending_wgmmas, wg2 as int, reg.id);
            }
            if leader <= 128 + ct < leader + 128 {
                reveal(WgSymFile::matches_thread);
                reveal(expected_branch_hist);
            }
        }
        lemma_wg_cons_inv_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    g2
}

} // verus!
