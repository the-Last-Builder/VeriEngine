//! Retired entries preserve the consumer register invariant.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_frame_epi::*;
use super::cons_frame_inv::*;
use super::cons_frame_slots::*;
use super::cons_helpers::*;
use super::cons_inv_intro::*;
use super::cons_wgmma_sync::*;
use super::wgmma_queue::*;
use super::wgmma_sync_model::*;
use crate::tiled::pipeline::cta_inv::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Isolated `wg_cons_inv` preservation across `WgmmaWaitGroup { max_pending: 0 }`.
pub(super) proof fn lemma_cons_wgmma_wait_cons(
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
        wg_prologue_inv(ctx, plan, pre, g),
        wg_cons_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        cta_state_shapes(pre, ctx.n_threads()),
        cta_state_shapes(post, ctx.n_threads()),
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let cwg0 = wg - 1;
            let leader = 128 * wg;
            let spc = pcs.cons_wgmma_wait_pc as nat;
            let cutoff = pre.next_wgmma_group[wg];
            let mine = wg_pending_of(pre.pending_wgmmas, wg as nat);
            let d_id_set = regf32_seq_set(pcs.cons_acc_regs@);
            &&& post.barriers == pre.barriers && post.consumer_cursor == pre.consumer_cursor
            &&& post.global_ideal == pre.global_ideal && post.next_wgmma_group
                == pre.next_wgmma_group
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
                == pre.wgmma_unfenced_f
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& mine.len() == lay.k_steps as nat && mine.len() >= 1
            &&& wg_pending_of(post.pending_wgmmas, wg as nat).len() == 0
            &&& (forall|g2n: nat|
                g2n != wg as nat ==> #[trigger] wg_pending_of(post.pending_wgmmas, g2n)
                    == wg_pending_of(pre.pending_wgmmas, g2n))
            &&& (forall|pi: int|
                0 <= pi < post.pending_wgmmas.len() ==> 1 <= (
                #[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs())
            &&& (forall|t: int|
                0 <= t < ctx.n_threads() && !(leader <= t < leader + 128) ==> post.threads[t]
                    == pre.threads[t] && post.ideal_regs[t] == pre.ideal_regs[t])
            &&& (forall|lt: int|
                0 <= lt < 128 ==> {
                    let th = #[trigger] post.threads[leader + lt];
                    let pth = pre.threads[leader + lt];
                    &&& pth.pc == spc && th.pc == pcs.cons_arr_empty_pc
                    &&& th.r == pth.r && th.rd == pth.rd && th.p == pth.p && th.h == pth.h
                        && th.f.len() == pth.f.len()
                })
            &&& (forall|lt: int, id: int|
                0 <= lt < 128 && 0 <= id < pre.threads[leader + lt].f.len() ==> (
                #[trigger] post.threads[leader + lt].f[id]) == (if d_id_set.contains(id as u32) {
                    Some(mine.last().result_words[lt][id as u32])
                } else {
                    pre.threads[leader + lt].f[id]
                }))
            &&& (forall|lt: int, id: u32|
                0 <= lt < 128 ==> #[trigger] post.ideal_regs[leader + lt].get(id) == (
                if d_id_set.contains(id) {
                    Some(mine.last().result_ideals[lt][id])
                } else {
                    pre.ideal_regs[leader + lt].get(id)
                }))
            &&& (forall|u: int, mb: int|
                0 <= u < ctx.n_threads() && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                    ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                    >= pre.tma_acquired[u][mb])
            &&& (forall|pi: int|
                0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                    == wg as nat ==> pre.pending_wgmmas[pi].d_reg_ids == d_id_set)
            &&& cutoff == pre.next_wgmma_group[wg]
        }),
    ensures
        wg_cons_inv(
            ctx,
            plan,
            post,
            WgGhost {
                wgmma_k: g.wgmma_k.update(wg - 1, 0nat),
                wgmma_committed: g.wgmma_committed.update(wg - 1, false),
                ..g
            },
        ),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let cwg0 = wg - 1;
    let leader = 128 * wg;
    let spc = pcs.cons_wgmma_wait_pc as nat;
    let mine = wg_pending_of(pre.pending_wgmmas, wg as nat);
    let d_id_set = regf32_seq_set(pcs.cons_acc_regs@);
    assert(plan.sym_at@[pcs.cons_arr_empty_pc as int] == plan.sym_at@[spc as int] && (forall|a: int|

        0 <= a < pcs.cons_acc_regs@.len() ==> (#[trigger] pcs.cons_acc_regs@[a]).id
            < ctx.p.reg_f_count)) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    assert(g.cons_iter.len() == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat
        && g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len() == lay.cons_threads()
        && (forall|ct: int|
        0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc())) by {
        reveal(wg_cons_inv);
    }
    let g2 = WgGhost {
        wgmma_k: g.wgmma_k.update(cwg0, 0nat),
        wgmma_committed: g.wgmma_committed.update(cwg0, false),
        ..g
    };
    let iter0 = g.cons_iter[128 * cwg0];
    assert forall|cwg: int|
        #![trigger g2.wgmma_k[cwg]]
        0 <= cwg < lay.cons_wgs as int implies wg_cons_wg_ok(ctx, plan, post, g2, cwg) by {
        let wg2 = (1 + cwg) as nat;
        reveal(wg_pending_of);
        assert(post.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(
            post.pending_wgmmas,
            wg2,
        ));
        assert(pre.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(pre.pending_wgmmas, wg2));
        if cwg != cwg0 {
            assert(post.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg2)
                =~= pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg2));
            lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg);
        } else {
            lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg0);
            assert(post.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg2).len() == 0);
            assert(post.threads[leader + 0].pc == pcs.cons_arr_empty_pc && post.threads[128 * (1
                + cwg0)].pc == pcs.cons_arr_empty_pc);
            assert forall|lt: int| 0 <= lt < 128 implies #[trigger] wg_cons_wgmma_iter(
                pcs,
                g2,
                post,
                128 * cwg0 + lt,
            ) == wg_cons_wgmma_iter(pcs, g2, post, 128 * cwg0) && post.threads[128 * (1 + cwg0)
                + lt].pc == pcs.cons_arr_empty_pc by {
                assert(128 * (1 + cwg0) + lt == leader + lt);
                assert(post.threads[leader + lt].pc == pcs.cons_arr_empty_pc && post.threads[leader
                    + 0].pc == pcs.cons_arr_empty_pc);
                assert(g2.cons_iter[128 * cwg0 + lt] == iter0 && g2.cons_iter[128 * cwg0] == iter0);
            }
        }
    }
    assert forall|ct: int|
        #![trigger post.threads[128 + ct]]
        0 <= ct < lay.cons_threads() implies wg_cons_thread_ok(ctx, plan, post, g2, ct) by {
        let cwg = ct / 128;
        let wg2 = (1 + cwg) as nat;
        lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
        reveal(wg_cons_inv);
        reveal(wg_pending_of);
        let _ = pre.threads[128 + ct];
        assert(post.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(
            post.pending_wgmmas,
            wg2,
        ));
        assert(pre.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(pre.pending_wgmmas, wg2));
        if cwg != cwg0 {
            assert forall|a: int| 0 <= a < lay.num_acc() implies ({
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                wgmma_latest_pending(post.pending_wgmmas, wg2 as int, reg.id)
                    == wgmma_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id)
            }) by {
                let reg = pcs.cons_acc_regs@[a];
                lemma_regf32_seq_set_contains(pcs.cons_acc_regs@, a);
                assert forall|pi: int|
                    0 <= pi < pre.pending_wgmmas.len() && (
                    #[trigger] pre.pending_wgmmas[pi]).warpgroup
                        == wg2 implies pre.pending_wgmmas[pi].d_reg_ids.contains(reg.id) by {
                    lemma_filter_elem_in_seq(pre.pending_wgmmas, wg_is_wg(wg2), pi);
                }
                assert forall|pi: int|
                    0 <= pi < post.pending_wgmmas.len() && (
                    #[trigger] post.pending_wgmmas[pi]).warpgroup
                        == wg2 implies post.pending_wgmmas[pi].d_reg_ids.contains(reg.id) by {
                    lemma_filter_elem_in_seq(post.pending_wgmmas, wg_is_wg(wg2), pi);
                }
                lemma_wg_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id);
                lemma_wg_latest_pending(post.pending_wgmmas, wg2 as int, reg.id);
            }
        } else {
            let lt = ct % 128;
            assert(128 + ct == leader + lt);
            reveal(WgSymFile::matches_thread);
            reveal(expected_branch_hist);
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), g.cons_iter[ct] % (lay.stages as nat));
            assert(tma_has_acquired(
                post.tma_acquired[leader + lt],
                fm,
                g.cons_iter[ct] / (lay.stages as nat),
            ));
            assert(wg_cons_steps(plan, post, g2, ct) == wg_cons_steps(plan, pre, g, ct)) by {
                assert(iter0 * (lay.k_steps as nat) + (lay.k_steps as nat) == (iter0 + 1) * (
                lay.k_steps as nat)) by (nonlinear_arith);
            }
            lemma_wg_filter_empty_implies_none(post.pending_wgmmas, wg as nat);
            assert forall|a: int| 0 <= a < lay.num_acc() implies ({
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                let iv = IdealValues { regs: post.ideal_regs[128 + ct], words: post.global_ideal };
                &&& wgmma_latest_pending(post.pending_wgmmas, wg, reg.id) is None
                &&& post.threads[128 + ct].f[reg.id as int] == Some(g2.acc_words[ct][a])
                &&& post.ideal_regs[128 + ct].dom().contains(reg.id)
                &&& ideal_reg(post.threads[128 + ct], iv, reg) == Some(
                    mine.last().result_ideals[lt][reg.id],
                )
                &&& mine.last().result_words[lt][reg.id] == g2.acc_words[ct][a]
                &&& wg_acc_word_ok(
                    ctx,
                    plan,
                    ct,
                    a,
                    g2.acc_words[ct][a],
                    mine.last().result_ideals[lt][reg.id],
                    wg_cons_steps(plan, post, g2, ct),
                )
            }) by {
                let reg = pcs.cons_acc_regs@[a];
                lemma_regf32_seq_set_contains(pcs.cons_acc_regs@, a);
                assert((reg.id as int) < pre.threads[128 + ct].f.len()) by {
                    reveal(wg_prologue_inv);
                    let _ = pre.threads[128 + ct];
                }
                lemma_wg_latest_pending(pre.pending_wgmmas, wg, reg.id);
                lemma_wg_latest_pending(post.pending_wgmmas, wg, reg.id);
                assert(wgmma_latest_pending(pre.pending_wgmmas, wg, reg.id) == Some(mine.last()));
                assert(post.threads[leader + lt].f[reg.id as int] == Some(
                    mine.last().result_words[lt][reg.id],
                ));
                assert(post.ideal_regs[leader + lt].get(reg.id) == Some(
                    mine.last().result_ideals[lt][reg.id],
                ));
            }
        }
    }
    lemma_wg_cons_inv_intro(ctx, plan, post, g2);
}

/// Filtering `pending_wgmmas` preserves `1 <= pw.warpgroup < n_wgs`.
pub(super) proof fn lemma_filter_subset_prop(
    s: Seq<PendingWgmma>,
    pred: spec_fn(PendingWgmma) -> bool,
    n_wgs: nat,
)
    requires
        forall|i: int| 0 <= i < s.len() ==> 1 <= (#[trigger] s[i]).warpgroup < n_wgs,
    ensures
        forall|i: int|
            0 <= i < s.filter(pred).len() ==> 1 <= (#[trigger] s.filter(pred)[i]).warpgroup < n_wgs,
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let prev = s.drop_last();
        assert forall|i: int| 0 <= i < prev.len() implies 1 <= (#[trigger] prev[i]).warpgroup
            < n_wgs by {
            assert(prev[i] == s[i]);
        }
        lemma_filter_subset_prop(prev, pred, n_wgs);
        assert(s.last() == s[s.len() - 1]);
    }
}

/// Filtering `pending_wgmmas` preserves `pending_wgmmas_words_bounded`.
pub(super) proof fn lemma_filter_words_bounded(
    s: Seq<PendingWgmma>,
    pred: spec_fn(PendingWgmma) -> bool,
)
    requires
        pending_wgmmas_words_bounded(s),
    ensures
        pending_wgmmas_words_bounded(s.filter(pred)),
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let prev = s.drop_last();
        assert(pending_wgmmas_words_bounded(prev)) by {
            assert forall|i: int, lt: int, id: u32|
                #![trigger prev[i].result_words[lt][id]]
                #![trigger prev[i].result_words[lt].dom().contains(id)]
                0 <= i < prev.len() && 0 <= lt < prev[i].result_words.len()
                    && prev[i].result_words[lt].dom().contains(id) implies 0
                <= prev[i].result_words[lt][id] < 4294967296 by {
                assert(prev[i] == s[i] && s[i].result_words[lt].dom().contains(id));
            }
        }
        lemma_filter_words_bounded(prev, pred);
        assert(s.last() == s[s.len() - 1]);
    }
}

} // verus!
