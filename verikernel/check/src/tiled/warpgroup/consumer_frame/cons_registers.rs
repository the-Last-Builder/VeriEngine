//! Preserve register and accumulator facts for scalar instructions.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::{WgCtx, WgPlan};
use super::cons_frame_inv::*;
use super::cons_loop_pure::*;
use super::pure_step_uniq::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Isolated `wg_cons_inv` preservation for pure consumer loop steps (`lemma_cons_loop_pure_step`).
#[verifier::rlimit(40)]
pub(super) proof fn lemma_cons_pure_cons_inv(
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
        g.bar_done && g2.bar_done && g2.cons_iter == g.cons_iter && g2.wgmma_k == g.wgmma_k
            && g2.wgmma_committed == g.wgmma_committed && g2.wg_reg_done == g.wg_reg_done
            && g2.slots == g.slots,
        128 <= t < ctx.n_threads() && ctx.n_threads() == 128 + plan.layout.cons_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let lines = ctx.lines();
            let ct = t - 128;
            let pc = pre.threads[t].pc as int;
            let k = g.cons_iter[ct];
            let cwg = ct / 128;
            let wg = (1 + cwg) as nat;
            &&& 0 < pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc
                < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc < pcs.cons_wait_pc
                < pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc < pcs.cons_commit_pc
                < pcs.cons_wgmma_wait_pc < pcs.cons_arr_empty_pc < pcs.cons_back_bra_pc
                < pcs.cons_exit_label_pc < pcs.done_label_pc < pcs.ret_pc < lines.len()
            &&& pcs.cons_wgmma_pcs@.len() == lay.k_steps as nat
            &&& (forall|ks: int|
                0 <= ks < lay.k_steps as int ==> pcs.cons_wgmma_fence_pc < (
                #[trigger] pcs.cons_wgmma_pcs@[ks]) < pcs.cons_commit_pc)
            &&& ((pcs.bar_sync_pc < pc < pcs.split_bra_pc) || (pcs.cons_inc_pc < pc
                < pcs.cons_hdr_pc) || (pcs.cons_hdr_pc < pc < pcs.cons_cond_bra_pc) || (
            pcs.cons_cond_bra_pc < pc < pcs.cons_wait_label_pc) || (pcs.cons_wait_bra_pc < pc
                < pcs.cons_wgmma_fence_pc) || (pcs.cons_wgmma_fence_pc < pc < pcs.cons_commit_pc
                && (forall|ks: int|
                0 <= ks < pcs.cons_wgmma_pcs@.len() ==> pcs.cons_wgmma_pcs@[ks] as int != pc)) || (
            pcs.cons_arr_empty_pc < pc < pcs.cons_back_bra_pc))
            &&& post.threads[t].pc == (pc + 1) as nat
            &&& (forall|ct2: int|
                0 <= ct2 < lay.cons_threads() && ct2 != ct ==> #[trigger] post.threads[128 + ct2]
                    == pre.threads[128 + ct2])
            &&& plan.sym_at@[pc + 1].matches_thread(wg_eval_env(ctx, plan, t, k), post.threads[t])
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& post.consumer_cursor == pre.consumer_cursor && post.barriers == pre.barriers
                && post.tma_acquired == pre.tma_acquired
            &&& post.global_ideal == pre.global_ideal && post.pending_wgmmas == pre.pending_wgmmas
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.next_wgmma_group
                == pre.next_wgmma_group
            &&& (forall|wg2: int|
                1 <= wg2 < lay.n_wgs() && wg2 != (wg as int)
                    ==> #[trigger] post.wgmma_unfenced_f[wg2] == pre.wgmma_unfenced_f[wg2])
            &&& (pc >= pcs.cons_hdr_pc as int ==> post.wgmma_unfenced_f[wg as int]
                == pre.wgmma_unfenced_f[wg as int] && post.threads[t].f == pre.threads[t].f
                && post.ideal_regs == pre.ideal_regs && g2.acc_words == g.acc_words)
            &&& (pc < pcs.cons_hdr_pc as int ==> (forall|ct2: int|
                0 <= ct2 < lay.cons_threads() && ct2 != ct ==> #[trigger] post.ideal_regs[128 + ct2]
                    == pre.ideal_regs[128 + ct2] && g2.acc_words[ct2] == g.acc_words[ct2]))
            &&& (pc + 1 < pcs.cons_hdr_pc as int ==> g2.acc_words == g.acc_words && (forall|a: int|
                0 <= a < lay.num_acc() ==> {
                    let reg = #[trigger] pcs.cons_acc_regs@[a];
                    forall|zpc: int|
                        (pcs.cons_inc_pc as int) < zpc < pc + 1 && #[trigger] lines[zpc] == (
                        FlatPtxLine::Inst {
                            inst: KernelInst::MovF32 {
                                dst_f: reg,
                                src_f32: F32Operand::Bits { bits: 0 },
                            },
                        }) ==> post.threads[t].f[reg.id as int] == Some(0)
                            && !post.ideal_regs[t].dom().contains(reg.id)
                }))
            &&& (pc + 1 == pcs.cons_hdr_pc as int ==> g2.acc_words == g.acc_words.update(
                ct,
                Seq::new(lay.num_acc(), |_: int| 0int),
            ) && (forall|a: int|
                0 <= a < lay.num_acc() ==> {
                    let reg = #[trigger] pcs.cons_acc_regs@[a];
                    let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
                    &&& post.threads[t].f[reg.id as int] == Some(0)
                    &&& !post.ideal_regs[t].dom().contains(reg.id)
                    &&& ideal_reg(post.threads[t], iv, reg) is Some
                    &&& wg_acc_word_ok(
                        ctx,
                        plan,
                        ct,
                        a,
                        0,
                        ideal_reg(post.threads[t], iv, reg)->Some_0,
                        0,
                    )
                }))
        }),
    ensures
        wg_cons_inv(ctx, plan, post, g2),
{
    reveal(wg_cons_inv);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let ct = t - 128;
    let pc = pre.threads[t].pc as int;
    let cwg = ct / 128;
    let wg = (1 + cwg) as nat;
    let lt = ct % 128;
    assert(0 <= ct < lay.cons_threads() && 128 + ct == t && pre.threads[128 + ct]
        == pre.threads[t]);
    assert(0 <= cwg < lay.cons_wgs as int && 0 <= lt < 128 && 128 * (1 + cwg) + lt == t);
    if pc + 1 == pcs.cons_hdr_pc as int {
        assert(g.wgmma_k[cwg] <= lay.k_steps as nat);
        assert(!(pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (1
            + cwg)].pc <= pcs.cons_wgmma_wait_pc)) by {
            if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (1
                + cwg)].pc <= pcs.cons_wgmma_wait_pc {
                assert(pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg) + lt].pc);
            }
        }
        assert(post.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0);
        lemma_wg_filter_empty_implies_none(post.pending_wgmmas, wg);
        assert forall|a: int| 0 <= a < lay.num_acc() implies wgmma_latest_pending(
            post.pending_wgmmas,
            wg as int,
            (#[trigger] pcs.cons_acc_regs@[a]).id,
        ) is None by {
            super::wgmma_queue::lemma_wg_latest_pending(
                post.pending_wgmmas,
                wg as int,
                pcs.cons_acc_regs@[a].id,
            );
            reveal(super::wgmma_queue::wg_pending_of);
        }
    }
    assert forall|cwg2: int|
        #![trigger g2.wgmma_k[cwg2]]
        0 <= cwg2 < lay.cons_wgs as int implies wg_cons_wg_ok(ctx, plan, post, g2, cwg2) by {
        lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg2);
        assert(0 <= 128 * cwg2 < lay.cons_threads() && 128 + 128 * cwg2 == 128 * (1 + cwg2));
        if 128 * cwg2 != ct {
            assert(post.threads[128 + 128 * cwg2] == pre.threads[128 + 128 * cwg2]);
        }
        assert forall|lt2: int| 0 <= lt2 < 128 implies {
            &&& (128 * (1 + cwg2) + lt2 == t || #[trigger] post.threads[128 * (1 + cwg2) + lt2]
                == pre.threads[128 * (1 + cwg2) + lt2])
            &&& ((pcs.cons_wgmma_fence_pc < post.threads[128 * (1 + cwg2) + lt2].pc
                && post.threads[128 * (1 + cwg2) + lt2].pc <= pcs.cons_wgmma_wait_pc) <==> (
            pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2) + lt2].pc && pre.threads[128 * (1
                + cwg2) + lt2].pc <= pcs.cons_wgmma_wait_pc))
        } by {
            let ct2 = 128 * cwg2 + lt2;
            assert(0 <= ct2 < lay.cons_threads() && 128 + ct2 == 128 * (1 + cwg2) + lt2 && 128 + ct2
                < pre.threads.len());
            if ct2 != ct {
                assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
            }
            if ct2 == ct && pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2)].pc
                && pre.threads[128 * (1 + cwg2)].pc <= pcs.cons_wgmma_wait_pc {
                assert(pc > pcs.cons_wgmma_fence_pc as int && pc + 1
                    <= pcs.cons_wgmma_wait_pc as int);
            }
        }
        if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2)].pc && pre.threads[128 * (1
            + cwg2)].pc <= pcs.cons_wgmma_wait_pc {
            if cwg2 == cwg {
                if g.wgmma_k[cwg] > 0 {
                    assert(pcs.cons_wgmma_fence_pc < pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int
                        - 1]);
                }
                assert(pre.threads[128 * (1 + cwg) + lt].pc == pc as nat
                    && !g.wgmma_committed[cwg]);
                assert(pc > pcs.cons_wgmma_fence_pc as int && pc >= pcs.cons_hdr_pc as int && pc + 1
                    < pcs.cons_wgmma_wait_pc as int);
                if g.wgmma_k[cwg] < lay.k_steps as nat {
                    assert(pc != pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int] as int);
                }
            }
            assert(pcs.cons_wgmma_fence_pc < post.threads[128 * (1 + cwg2) + 0int].pc
                && post.threads[128 * (1 + cwg2) + 0int].pc <= pcs.cons_wgmma_wait_pc);
        }
        assert forall|lt2: int| 0 <= lt2 < 128 implies (#[trigger] wg_cons_wgmma_iter(
            pcs,
            g2,
            post,
            128 * cwg2 + lt2,
        )) == wg_cons_wgmma_iter(pcs, g, pre, 128 * cwg2 + lt2) by {
            let ct2 = 128 * cwg2 + lt2;
            assert(0 <= ct2 < lay.cons_threads() && 128 + ct2 == 128 * (1 + cwg2) + lt2 && 128 + ct2
                < pre.threads.len());
            if ct2 != ct {
                assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
            }
        }
    }
    assert(post.threads[t].pc != pcs.cons_wait_bra_pc as nat);
    assert forall|ct2: int|
        #![trigger post.threads[128 + ct2]]
        0 <= ct2 < lay.cons_threads() implies wg_cons_thread_ok(ctx, plan, post, g2, ct2) by {
        assert(0 <= 128 + ct2 < pre.threads.len());
        if ct2 == ct {
            assert(128 + ct == t);
            if pc >= pcs.cons_hdr_pc as int {
                assert(wg_cons_steps(plan, post, g2, ct) == wg_cons_steps(plan, pre, g, ct));
                assert forall|a: int| 0 <= a < lay.num_acc() implies {
                    let reg = #[trigger] pcs.cons_acc_regs@[a];
                    let iv_post = IdealValues {
                        regs: post.ideal_regs[t],
                        words: post.global_ideal,
                    };
                    let iv_pre = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
                    ideal_reg(post.threads[t], iv_post, reg) == ideal_reg(
                        pre.threads[t],
                        iv_pre,
                        reg,
                    )
                } by {}
            }
        } else {
            assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
        }
    }
    lemma_wg_cons_inv_intro(ctx, plan, post, g2);
}

} // verus!
