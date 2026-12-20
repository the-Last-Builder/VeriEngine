//! Consumer invariant across branches and labels.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::{WgCtx, WgEpiloguePlan, WgLayout, WgPlan};
use super::cons_frame_inv::*;
use super::pure_step_uniq::*;
use crate::tiled::pipeline::cta_inv::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Isolated `wg_cons_inv` preservation for consumer loop control-flow steps.
pub(super) proof fn lemma_cons_ctrl_cons_inv(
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
        g.bar_done && g2.bar_done && g2.wgmma_k == g.wgmma_k && g2.wgmma_committed
            == g.wgmma_committed && g2.acc_words == g.acc_words && g2.wg_reg_done == g.wg_reg_done
            && g2.slots == g.slots,
        128 <= t < ctx.n_threads() && ctx.n_threads() == 128 + plan.layout.cons_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.warp_branch_history.len() == ctx.n_threads() && pre.wg_branch_history.len()
            == ctx.n_threads(),
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let lines = ctx.lines();
            let ct = t - 128;
            let pc = pre.threads[t].pc as int;
            let k = g.cons_iter[ct];
            &&& 0 < pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc
                < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc < pcs.cons_wait_pc
                < pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc < pcs.cons_commit_pc
                < pcs.cons_wgmma_wait_pc < pcs.cons_arr_empty_pc < pcs.cons_back_bra_pc
                < pcs.cons_exit_label_pc < pcs.done_label_pc < pcs.ret_pc < lines.len()
            &&& pcs.cons_label_pc + 1 == pcs.cons_inc_pc
            &&& pcs.cons_wait_label_pc + 1 == pcs.cons_wait_pc
            &&& pcs.done_label_pc + 1 == pcs.ret_pc
            &&& pcs.cons_wgmma_pcs@.len() == lay.k_steps as nat
            &&& (forall|ks: int|
                0 <= ks < lay.k_steps as int ==> pcs.cons_wgmma_fence_pc < (
                #[trigger] pcs.cons_wgmma_pcs@[ks]) < pcs.cons_commit_pc)
            &&& (pc == pcs.split_bra_pc || pc == pcs.cons_label_pc || pc == pcs.cons_hdr_pc || pc
                == pcs.cons_cond_bra_pc || pc == pcs.cons_wait_label_pc || pc
                == pcs.cons_wait_bra_pc || pc == pcs.cons_back_bra_pc || pc
                == pcs.cons_exit_label_pc || pc == pcs.done_label_pc)
            &&& (pc == pcs.split_bra_pc as int ==> post.threads[t].pc == pcs.cons_label_pc as nat
                && post.warp_branch_history == (if branch_controls_scope(
                lines,
                pc,
                CollectiveScope::Warp,
            ) {
                pre.warp_branch_history.update(
                    t,
                    pre.warp_branch_history[t].push((pc as nat, true)),
                )
            } else {
                pre.warp_branch_history
            }) && post.wg_branch_history == (if branch_controls_scope(
                lines,
                pc,
                CollectiveScope::Warpgroup,
            ) {
                pre.wg_branch_history.update(t, pre.wg_branch_history[t].push((pc as nat, true)))
            } else {
                pre.wg_branch_history
            }))
            &&& (pc == pcs.cons_cond_bra_pc as int ==> {
                let taken = k == lay.trips();
                &&& post.threads[t].pc == (if taken {
                    pcs.cons_exit_label_pc as nat
                } else {
                    (pc + 1) as nat
                })
                &&& post.warp_branch_history == (if branch_controls_scope(
                    lines,
                    pc,
                    CollectiveScope::Warp,
                ) {
                    pre.warp_branch_history.update(
                        t,
                        pre.warp_branch_history[t].push((pc as nat, taken)),
                    )
                } else {
                    pre.warp_branch_history
                })
                &&& post.wg_branch_history == (if branch_controls_scope(
                    lines,
                    pc,
                    CollectiveScope::Warpgroup,
                ) {
                    pre.wg_branch_history.update(
                        t,
                        pre.wg_branch_history[t].push((pc as nat, taken)),
                    )
                } else {
                    pre.wg_branch_history
                })
            })
            &&& (pc == pcs.cons_wait_bra_pc as int ==> {
                let wp = wg_wait_pred(lines, pcs.cons_wait_pc);
                &&& (wp.id as int) < pre.threads[t].p.len()
                    && pre.threads[t].p[wp.id as int] is Some
                &&& post.threads[t].pc == (if pre.threads[t].p[wp.id as int] == Some(true) {
                    (pc + 1) as nat
                } else {
                    pcs.cons_wait_label_pc as nat
                })
                &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                    == pre.wg_branch_history
            })
            &&& (pc == pcs.cons_back_bra_pc as int ==> post.threads[t].pc == pcs.cons_hdr_pc as nat
                && g2.cons_iter == g.cons_iter.update(ct, k + 1) && post.warp_branch_history
                == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history)
            &&& (pc != pcs.cons_back_bra_pc as int ==> g2.cons_iter == g.cons_iter)
            &&& ((pc == pcs.cons_label_pc || pc == pcs.cons_hdr_pc || pc == pcs.cons_wait_label_pc
                || pc == pcs.cons_exit_label_pc || pc == pcs.done_label_pc) ==> post.threads[t].pc
                == (pc + 1) as nat && post.warp_branch_history == pre.warp_branch_history
                && post.wg_branch_history == pre.wg_branch_history)
            &&& (post.threads[t].pc < pcs.done_label_pc
                ==> plan.sym_at@[post.threads[t].pc as int].matches_thread(
                wg_eval_env(ctx, plan, t, g2.cons_iter[ct]),
                post.threads[t],
            ))
            &&& post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p
            &&& (forall|ct2: int|
                0 <= ct2 < lay.cons_threads() && ct2 != ct ==> #[trigger] post.threads[128 + ct2]
                    == pre.threads[128 + ct2])
            &&& post.consumer_cursor == pre.consumer_cursor && post.barriers == pre.barriers
                && post.tma_acquired == pre.tma_acquired
            &&& post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
                == pre.wgmma_seen_fence
            &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f && post.next_wgmma_group
                == pre.next_wgmma_group
        }),
    ensures
        wg_cons_inv(ctx, plan, post, g2),
{
    let lay = plan.layout;
    let pcs = plan.pcs;
    let lines = ctx.lines();
    let ct = t - 128;
    let pc = pre.threads[t].pc as int;
    let k = g.cons_iter[ct];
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
                    if g.wgmma_k[cwg2] > 0 {
                        assert(pcs.cons_wgmma_fence_pc < pcs.cons_wgmma_pcs@[g.wgmma_k[cwg2] as int
                            - 1]);
                    }
                    if g.wgmma_k[cwg2] < lay.k_steps as nat {
                        assert(pcs.cons_wgmma_pcs@[g.wgmma_k[cwg2] as int] < pcs.cons_commit_pc);
                    }
                    assert(pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2) + lt].pc
                        <= pcs.cons_wgmma_wait_pc);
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
            if ct2 != ct {
                assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
            }
        }
        lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg2);
    }
    assert(post.threads[t].pc != pcs.cons_wait_bra_pc as nat);
    assert forall|ct2: int|
        #![trigger post.threads[128 + ct2]]
        0 <= ct2 < lay.cons_threads() implies wg_cons_thread_ok(ctx, plan, post, g2, ct2) by {
        reveal(wg_cons_inv);
        assert(0 <= 128 + ct2 < pre.threads.len());
        if ct2 == ct {
            assert(128 + ct == t && pre.threads[128 + ct] == pre.threads[t]);
            if pc == pcs.split_bra_pc as int {
                reveal(expected_branch_hist);
                assert(expected_branch_hist(
                    pcs.cons_cond_bra_pc,
                    0,
                    false,
                    false,
                    branch_controls_scope(
                        lines,
                        pcs.cons_cond_bra_pc as int,
                        CollectiveScope::Warp,
                    ),
                ) =~= Seq::empty());
                assert(expected_branch_hist(
                    pcs.cons_cond_bra_pc,
                    0,
                    false,
                    false,
                    branch_controls_scope(
                        lines,
                        pcs.cons_cond_bra_pc as int,
                        CollectiveScope::Warpgroup,
                    ),
                ) =~= Seq::empty());
                if branch_controls_scope(lines, pc, CollectiveScope::Warp) {
                    assert(Seq::<(nat, bool)>::empty().push((pc as nat, true)) =~= seq![
                        (pc as nat, true),
                    ]);
                    assert(seq![(pc as nat, true)] + Seq::<(nat, bool)>::empty() =~= seq![
                        (pc as nat, true),
                    ]);
                } else {
                    assert(Seq::<(nat, bool)>::empty() + Seq::<(nat, bool)>::empty()
                        =~= Seq::empty());
                }
                if branch_controls_scope(lines, pc, CollectiveScope::Warpgroup) {
                    assert(Seq::<(nat, bool)>::empty().push((pc as nat, true)) =~= seq![
                        (pc as nat, true),
                    ]);
                    assert(seq![(pc as nat, true)] + Seq::<(nat, bool)>::empty() =~= seq![
                        (pc as nat, true),
                    ]);
                } else {
                    assert(Seq::<(nat, bool)>::empty() + Seq::<(nat, bool)>::empty()
                        =~= Seq::empty());
                }
            }
            if pc == pcs.cons_cond_bra_pc as int {
                reveal(expected_branch_hist);
                let pw = if branch_controls_scope(
                    lines,
                    pcs.split_bra_pc as int,
                    CollectiveScope::Warp,
                ) {
                    seq![(pcs.split_bra_pc as nat, true)]
                } else {
                    Seq::empty()
                };
                let pwg = if branch_controls_scope(
                    lines,
                    pcs.split_bra_pc as int,
                    CollectiveScope::Warpgroup,
                ) {
                    seq![(pcs.split_bra_pc as nat, true)]
                } else {
                    Seq::empty()
                };
                let taken = k == lay.trips();
                let bw = expected_branch_hist(
                    pcs.cons_cond_bra_pc,
                    k,
                    false,
                    false,
                    branch_controls_scope(lines, pc, CollectiveScope::Warp),
                );
                let nw = expected_branch_hist(
                    pcs.cons_cond_bra_pc,
                    k,
                    !taken,
                    taken,
                    branch_controls_scope(lines, pc, CollectiveScope::Warp),
                );
                if branch_controls_scope(lines, pc, CollectiveScope::Warp) {
                    assert((pw + bw).push((pc as nat, taken)) =~= pw + nw);
                }
                let bwg = expected_branch_hist(
                    pcs.cons_cond_bra_pc,
                    k,
                    false,
                    false,
                    branch_controls_scope(lines, pc, CollectiveScope::Warpgroup),
                );
                let nwg = expected_branch_hist(
                    pcs.cons_cond_bra_pc,
                    k,
                    !taken,
                    taken,
                    branch_controls_scope(lines, pc, CollectiveScope::Warpgroup),
                );
                if branch_controls_scope(lines, pc, CollectiveScope::Warpgroup) {
                    assert((pwg + bwg).push((pc as nat, taken)) =~= pwg + nwg);
                }
            }
            if pc == pcs.cons_back_bra_pc as int {
                reveal(expected_branch_hist);
                assert(expected_branch_hist(
                    pcs.cons_cond_bra_pc,
                    k,
                    true,
                    false,
                    branch_controls_scope(
                        lines,
                        pcs.cons_cond_bra_pc as int,
                        CollectiveScope::Warp,
                    ),
                ) =~= expected_branch_hist(
                    pcs.cons_cond_bra_pc,
                    k + 1,
                    false,
                    false,
                    branch_controls_scope(
                        lines,
                        pcs.cons_cond_bra_pc as int,
                        CollectiveScope::Warp,
                    ),
                ));
                assert(expected_branch_hist(
                    pcs.cons_cond_bra_pc,
                    k,
                    true,
                    false,
                    branch_controls_scope(
                        lines,
                        pcs.cons_cond_bra_pc as int,
                        CollectiveScope::Warpgroup,
                    ),
                ) =~= expected_branch_hist(
                    pcs.cons_cond_bra_pc,
                    k + 1,
                    false,
                    false,
                    branch_controls_scope(
                        lines,
                        pcs.cons_cond_bra_pc as int,
                        CollectiveScope::Warpgroup,
                    ),
                ));
                assert forall|si: nat| si < lay.stages as nat implies {
                    let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                    wg_cursor_val(post.consumer_cursor[t], fm) == slot_laps_done(
                        k + 1,
                        lay.stages as nat,
                        si,
                    )
                } by {
                    lemma_slot_laps_step(k, lay.stages as nat, si);
                }
            }
            assert(wg_cons_steps(plan, post, g2, ct) == wg_cons_steps(plan, pre, g, ct));
            assert forall|a: int|
                0 <= a < lay.num_acc() && post.threads[t].pc >= pcs.cons_hdr_pc implies {
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                let iv_post = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
                let iv_pre = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
                ideal_reg(post.threads[t], iv_post, reg) == ideal_reg(pre.threads[t], iv_pre, reg)
            } by {}
        } else {
            assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
        }
    }
    lemma_wg_cons_inv_intro(ctx, plan, post, g2);
}

} // verus!
