//! Consumer arrival bookkeeping and pending arrival counts.
use super::super::plan_geo::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgPlan};
pub use super::cons_frame_epi::*;
pub use super::cons_frame_slots::*;
pub use super::cons_helpers::*;
pub use super::cons_inv_intro::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// A single `false` entry forces `wg_count_false(bs) >= 1`.
pub proof fn lemma_wg_count_false_one(bs: Seq<bool>, i: int)
    requires
        0 <= i < bs.len(),
        !bs[i],
    ensures
        wg_count_false(bs) >= 1,
    decreases bs.len(),
{
    if i < bs.len() - 1 {
        lemma_wg_count_false_one(bs.drop_last(), i);
    }
}

/// Two distinct `false` indices force `wg_count_false(bs) >= 2`.
pub proof fn lemma_wg_count_false_two(bs: Seq<bool>, i: int, j: int)
    requires
        0 <= i < bs.len(),
        0 <= j < bs.len(),
        i != j,
        !bs[i] && !bs[j],
    ensures
        wg_count_false(bs) >= 2,
    decreases bs.len(),
{
    let n = bs.len() as int;
    if i == n - 1 || j == n - 1 {
        let o = if i == n - 1 {
            j
        } else {
            i
        };
        lemma_wg_count_false_one(bs.drop_last(), o);
    } else {
        lemma_wg_count_false_two(bs.drop_last(), i, j);
    }
}

/// Isolated `wg_cons_inv` preservation for `MbarrierArrive(empty[si])`.
pub proof fn lemma_cons_arrive_cons_inv(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
    t: int,
)
    requires
        wg_cons_inv(ctx, plan, pre, g),
        plan.layout.stages >= 2 && plan.layout.cons_wgs >= 1,
        g.slots.len() == plan.layout.stages as nat,
        g.bar_done && g2.bar_done && g2.cons_iter == g.cons_iter && g2.wgmma_k == g.wgmma_k
            && g2.wgmma_committed == g.wgmma_committed && g2.acc_words == g.acc_words
            && g2.wg_reg_done == g.wg_reg_done,
        128 <= t < ctx.n_threads() && ctx.n_threads() == 128 + plan.layout.cons_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let stgs = lay.stages as nat;
            let ct = t - 128;
            let k = g.cons_iter[ct];
            let si = k % stgs;
            let ep = k / stgs;
            &&& pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc
                < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc < pcs.cons_wait_pc
            &&& pcs.cons_wait_pc < pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc
                < pcs.cons_commit_pc < pcs.cons_wgmma_wait_pc < pcs.cons_arr_empty_pc
            &&& pcs.cons_arr_empty_pc < pcs.cons_back_bra_pc < pcs.cons_exit_label_pc
                < pcs.done_label_pc < pcs.ret_pc
            &&& pcs.cons_wgmma_pcs@.len() == lay.k_steps as nat
            &&& (forall|ks: int|
                0 <= ks < lay.k_steps as int ==> pcs.cons_wgmma_fence_pc < (
                #[trigger] pcs.cons_wgmma_pcs@[ks]) < pcs.cons_commit_pc)
            &&& k < lay.trips() && pre.threads[t].pc == pcs.cons_arr_empty_pc as nat
            &&& plan.sym_at@[pcs.cons_arr_empty_pc as int + 1]
                == plan.sym_at@[pcs.cons_arr_empty_pc as int]
            &&& post.threads == pre.threads.update(
                t,
                spec_with_pc(pre.threads[t], pcs.cons_arr_empty_pc as nat + 1),
            )
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& post.consumer_cursor == pre.consumer_cursor && post.tma_acquired == pre.tma_acquired
            &&& post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
                == pre.wgmma_seen_fence
            &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f && post.next_wgmma_group
                == pre.next_wgmma_group
            &&& (forall|s2: nat|
                s2 < stgs ==> {
                    let f2 = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), s2);
                    post.barriers[f2] == pre.barriers[f2]
                })
            &&& match g.slots[si as int] {
                SlotPhase::Readable { epoch, arrived } => {
                    let rem = wg_count_false(arrived);
                    let arrived2 = arrived.update(ct, true);
                    &&& epoch == ep && arrived.len() == lay.cons_threads() && !arrived[ct] && rem
                        > 0
                    &&& (rem > 1 ==> g2.slots == g.slots.update(
                        si as int,
                        SlotPhase::Readable { epoch: ep, arrived: arrived2 },
                    ))
                    &&& (rem == 1 ==> g2.slots == g.slots.update(
                        si as int,
                        SlotPhase::Empty { epoch: ep + 1 },
                    ) && (forall|ct2: int| 0 <= ct2 < lay.cons_threads() ==> arrived2[ct2]))
                },
                _ => false,
            }
        }),
    ensures
        wg_cons_inv(ctx, plan, post, g2),
{
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let si = k % stgs;
    assert(g.cons_iter.len() == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat
        && g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len() == lay.cons_threads()
        && (forall|ct2: int|
        0 <= ct2 < lay.cons_threads() ==> (#[trigger] g.acc_words[ct2]).len() == lay.num_acc()) && (
    forall|pi: int|
        0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup
            < lay.n_wgs())) by {
        reveal(wg_cons_inv);
    }
    assert forall|cwg2: int|
        #![trigger g2.wgmma_k[cwg2]]
        0 <= cwg2 < lay.cons_wgs as int implies wg_cons_wg_ok(ctx, plan, post, g2, cwg2) by {
        assert forall|lt: int| 0 <= lt < 128 implies {
            let pth = pre.threads[128 * (1 + cwg2) + lt];
            let qth = #[trigger] post.threads[128 * (1 + cwg2) + lt];
            &&& ((pcs.cons_wgmma_fence_pc < qth.pc && qth.pc <= pcs.cons_wgmma_wait_pc) <==> (
            pcs.cons_wgmma_fence_pc < pth.pc && pth.pc <= pcs.cons_wgmma_wait_pc))
            &&& (pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2)].pc && pre.threads[128 * (1
                + cwg2)].pc <= pcs.cons_wgmma_wait_pc ==> qth == pth && g2.cons_iter[128 * cwg2
                + lt] == g.cons_iter[128 * cwg2 + lt])
        } by {
            let ct2 = 128 * cwg2 + lt;
            assert(0 <= ct2 < lay.cons_threads() && 128 + ct2 == 128 * (1 + cwg2) + lt && 128 + ct2
                < pre.threads.len());
            if ct2 == ct {
                assert(128 + ct == t);
                if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2)].pc && pre.threads[128 * (
                1 + cwg2)].pc <= pcs.cons_wgmma_wait_pc {
                    lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg2);
                    if g.wgmma_k[cwg2] < lay.k_steps as nat {
                        assert(pcs.cons_wgmma_pcs@[g.wgmma_k[cwg2] as int] < pcs.cons_commit_pc);
                    }
                    assert(pre.threads[128 * (1 + cwg2) + lt].pc <= pcs.cons_wgmma_wait_pc);
                }
            }
        }
        assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] wg_cons_wgmma_iter(
            pcs,
            g2,
            post,
            128 * cwg2 + lt,
        )) == wg_cons_wgmma_iter(pcs, g, pre, 128 * cwg2 + lt) by {
            let ct2 = 128 * cwg2 + lt;
            assert(0 <= ct2 < lay.cons_threads() && 128 + ct2 == 128 * (1 + cwg2) + lt && 128 + ct2
                < pre.threads.len());
        }
        lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg2);
    }
    assert forall|ct2: int|
        #![trigger post.threads[128 + ct2]]
        0 <= ct2 < lay.cons_threads() implies wg_cons_thread_ok(ctx, plan, post, g2, ct2) by {
        reveal(wg_cons_inv);
        assert(0 <= 128 + ct2 < pre.threads.len());
        lemma_mod_bound(k as int, stgs as int);
        if ct2 == ct {
            assert(128 + ct == t && pre.threads[128 + ct] == pre.threads[t]);
            assert(post.threads[t].pc == pcs.cons_arr_empty_pc as nat + 1 && post.threads[t].pc
                != pcs.cons_wait_bra_pc as nat);
            assert(!wg_passed_wait(
                ctx.lines(),
                pcs.cons_wait_pc,
                pcs.cons_wait_bra_pc,
                pcs.cons_arr_empty_pc,
                post.threads[t],
            ));
            assert(wg_passed_wait(
                ctx.lines(),
                pcs.cons_wait_pc,
                pcs.cons_wait_bra_pc,
                pcs.cons_back_bra_pc,
                post.threads[t],
            ));
            assert(plan.sym_at@[post.threads[t].pc as int].matches_thread(
                wg_eval_env(ctx, plan, t, k),
                post.threads[t],
            )) by {
                reveal(WgSymFile::matches_thread);
            }
            assert forall|a: int| 0 <= a < lay.num_acc() implies {
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                let iv_post = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
                let iv_pre = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
                ideal_reg(post.threads[t], iv_post, reg) == ideal_reg(pre.threads[t], iv_pre, reg)
            } by {}
        } else {
            let th2 = pre.threads[128 + ct2];
            let k2 = g.cons_iter[ct2];
            assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
            lemma_mod_bound(k2 as int, stgs as int);
            if k2 < lay.trips() && wg_passed_wait(
                ctx.lines(),
                pcs.cons_wait_pc,
                pcs.cons_wait_bra_pc,
                pcs.cons_arr_empty_pc,
                th2,
            ) {
                if k2 % stgs == si {
                    match g.slots[si as int] {
                        SlotPhase::Readable { arrived, .. } => {
                            assert(!arrived[ct] && !arrived[ct2] && ct != ct2);
                            lemma_wg_count_false_two(arrived, ct, ct2);
                            assert(arrived.update(ct, true)[ct2] == false);
                        },
                        _ => {},
                    }
                }
            }
        }
    }
    lemma_wg_cons_inv_intro(ctx, plan, post, g2);
}

} // verus!
