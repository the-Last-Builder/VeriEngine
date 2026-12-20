//! Isolated `wg_cons_inv` frame preservation lemma (`lemma_wg_cons_frame_unchanged`,
//! zero duplicate invariant trees; `<= 6` args/fn).
use super::super::plan_geo::wg_eval_env;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::WgSymFile;
use super::super::{WgCtx, WgLayout, WgPlan};
use super::tma_helpers::*;
use crate::tiled::pipeline::ring_layout::slot_laps_done;
use verikernel_model::ideal::{ideal_reg, IdealValues};
use verikernel_model::ir::{F32Operand, FlatPtxLine, KernelInst, RegF32};
use verikernel_model::satisfaction::general::*;
use verikernel_model::ThreadState;
use verimath_model::analysis::Cut;
use vstd::arithmetic::div_mod::lemma_mod_bound;
use vstd::prelude::*;

verus! {

/// Shared precondition bundle for `lemma_wg_cons_frame_unchanged`.
pub open spec fn wg_cons_frame_pre(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
) -> bool {
    &&& ctx.wf()
    &&& wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan)
    &&& wg_cons_inv(ctx, plan, pre, g)
    &&& g2.bar_done == g.bar_done
    &&& g2.cons_iter == g.cons_iter && g2.wgmma_k == g.wgmma_k && g2.wgmma_committed
        == g.wgmma_committed && g2.acc_words == g.acc_words
    &&& post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group
    &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
        == pre.wgmma_unfenced_f
    &&& (g2.bar_done ==> {
        let lay = plan.layout;
        let stgs = lay.stages as nat;
        &&& g2.wg_reg_done.len() == lay.n_wgs() && g.wg_reg_done.len() == lay.n_wgs()
        &&& (forall|wg: int| 1 <= wg < lay.n_wgs() ==> g2.wg_reg_done[wg] == g.wg_reg_done[wg])
        &&& g2.slots.len() == stgs && g.slots.len() == stgs
        &&& (forall|si: nat|
            si < stgs ==> match #[trigger] g.slots[si as int] {
                SlotPhase::Readable { epoch, arrived } => {
                    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
                    g2.slots[si as int] == (SlotPhase::Readable { epoch, arrived })
                        && post.barriers[fm].observed == pre.barriers[fm].observed
                },
                _ => true,
            })
        &&& (forall|ct: int|
            #![trigger post.threads[128 + ct]]
            0 <= ct < lay.cons_threads() ==> {
                let t = 128 + ct;
                // Store retirement changes only the issuer's memory view.
                &&& post.threads[t].pc == pre.threads[t].pc
                &&& post.threads[t].r == pre.threads[t].r && post.threads[t].rd == pre.threads[t].rd
                &&& post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p
                &&& post.ideal_regs[t] == pre.ideal_regs[t]
                &&& post.warp_branch_history[t] == pre.warp_branch_history[t]
                &&& post.wg_branch_history[t] == pre.wg_branch_history[t]
                &&& post.consumer_cursor[t] == pre.consumer_cursor[t]
                &&& post.tma_acquired[t] == pre.tma_acquired[t]
            })
    })
}

proof fn lemma_ideal_reg_indep_words(
    th: ThreadState,
    old_th: ThreadState,
    regs: Map<u32, Cut>,
    w1: Map<int, Cut>,
    w2: Map<int, Cut>,
    reg: RegF32,
)
    requires
        th.f == old_th.f,
    ensures
        ideal_reg(th, IdealValues { regs, words: w1 }, reg) == ideal_reg(
            old_th,
            IdealValues { regs, words: w2 },
            reg,
        ),
{
}

/// Thread-level (`forall|ct|`) slice of `wg_cons_inv` when `g.bar_done`.
spec fn wg_cons_threads_slice(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let cth = lay.cons_threads();
    let lines = ctx.lines();
    forall|ct: int|
        #![trigger st.threads[128 + ct]]
        0 <= ct < cth ==> {
            let t = 128 + ct;
            let cwg = ct / 128;
            let wg = (1 + cwg) as nat;
            let lt = ct % 128;
            let th = st.threads[t];
            let k = g.cons_iter[ct];
            let waited = wg_passed_wait(
                lines,
                pcs.cons_wait_pc,
                pcs.cons_wait_bra_pc,
                pcs.cons_arr_empty_pc,
                th,
            );
            let waited_cur = wg_passed_wait(
                lines,
                pcs.cons_wait_pc,
                pcs.cons_wait_bra_pc,
                pcs.cons_back_bra_pc,
                th,
            );
            &&& k <= lay.trips()
            &&& ((pcs.bar_sync_pc < th.pc <= pcs.split_bra_pc) || (pcs.cons_label_pc <= th.pc
                <= pcs.ret_pc))
            &&& (!g.wg_reg_done[wg as int] <==> th.pc <= pcs.cons_inc_pc)
            &&& (th.pc < pcs.cons_hdr_pc ==> k == 0)
            &&& (th.pc >= pcs.cons_exit_label_pc ==> k == lay.trips())
            &&& (pcs.cons_cond_bra_pc < th.pc <= pcs.cons_back_bra_pc ==> k < lay.trips())
            &&& (th.pc < pcs.done_label_pc ==> plan.sym_at@[th.pc as int].matches_thread(
                wg_eval_env(ctx, plan, t, k),
                th,
            ))
            &&& (th.pc == pcs.cons_wait_bra_pc ==> {
                let wp = wg_wait_pred(lines, pcs.cons_wait_pc);
                (wp.id as int) < th.p.len() && th.p[wp.id as int] is Some
            })
            &&& st.warp_branch_history[t] == wg_branch_hist_for(
                lines,
                plan,
                t,
                th.pc,
                k,
                CollectiveScope::Warp,
            )
            &&& st.wg_branch_history[t] == wg_branch_hist_for(
                lines,
                plan,
                t,
                th.pc,
                k,
                CollectiveScope::Warpgroup,
            )
            &&& (forall|si: nat|
                si < stgs ==> {
                    let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                    let laps = slot_laps_done(k, stgs, si);
                    wg_cursor_val(st.consumer_cursor[t], fm) == if k < lay.trips() && si == k % stgs
                        && waited_cur {
                        laps + 1
                    } else {
                        laps
                    }
                })
            &&& (k < lay.trips() && waited ==> {
                let si = k % stgs;
                let ep = k / stgs;
                let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
                &&& st.barriers[fm].observed
                &&& tma_has_acquired(st.tma_acquired[t], fm, ep)
                &&& match g.slots[si as int] {
                    SlotPhase::Readable { epoch, arrived } => epoch == ep && !arrived[ct],
                    _ => false,
                }
            })
            &&& (forall|a: int|
                0 <= a < lay.num_acc() ==> {
                    let reg = #[trigger] pcs.cons_acc_regs@[a];
                    if th.pc >= pcs.cons_hdr_pc {
                        let steps = wg_cons_steps(plan, st, g, ct);
                        match wgmma_latest_pending(st.pending_wgmmas, wg as int, reg.id) {
                            Some(pw) => pw.result_words.len() == 128 && pw.result_ideals.len()
                                == 128 && pw.result_words[lt].dom().contains(reg.id)
                                && pw.result_ideals[lt].dom().contains(reg.id)
                                && pw.result_words[lt][reg.id] == g.acc_words[ct][a]
                                && wg_acc_word_ok(
                                ctx,
                                plan,
                                ct,
                                a,
                                pw.result_words[lt][reg.id],
                                pw.result_ideals[lt][reg.id],
                                steps,
                            ),
                            None => {
                                let iv = IdealValues {
                                    regs: st.ideal_regs[t],
                                    words: st.global_ideal,
                                };
                                &&& th.f[reg.id as int] == Some(g.acc_words[ct][a])
                                &&& (steps > 0 ==> st.ideal_regs[t].dom().contains(reg.id))
                                &&& ideal_reg(th, iv, reg) is Some
                                &&& wg_acc_word_ok(
                                    ctx,
                                    plan,
                                    ct,
                                    a,
                                    g.acc_words[ct][a],
                                    ideal_reg(th, iv, reg)->Some_0,
                                    steps,
                                )
                            },
                        }
                    } else {
                        forall|zpc: int|
                            (pcs.cons_inc_pc as int) < zpc < (th.pc as int) && #[trigger] lines[zpc]
                                == (FlatPtxLine::Inst {
                                inst: KernelInst::MovF32 {
                                    dst_f: reg,
                                    src_f32: F32Operand::Bits { bits: 0 },
                                },
                            }) ==> th.f[reg.id as int] == Some(0)
                                && !st.ideal_regs[t].dom().contains(reg.id)
                    }
                })
        }
}

proof fn lemma_wg_cons_frame_threads(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        wg_cons_frame_pre(ctx, plan, pre, post, g, g2),
        g2.bar_done,
    ensures
        wg_cons_threads_slice(ctx, plan, post, g2),
{
    hide(WgLayout::full_bar_addr);
    hide(WgCtx::place);
    hide(wg_acc_word_ok);
    hide(wg_branch_hist_for);
    hide(slot_laps_done);
    hide(wgmma_latest_pending);
    hide(wg_cursor_val);
    hide(tma_has_acquired);

    hide(wg_wait_pred);
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_cons_inv);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let cth = lay.cons_threads();
    let lines = ctx.lines();
    assert forall|ct: int|
        #![trigger post.threads[128 + ct]]
        #![trigger pre.threads[128 + ct]]
        0 <= ct < cth implies {
        let t = 128 + ct;
        let cwg = ct / 128;
        let wg = (1 + cwg) as nat;
        let th = post.threads[t];
        let k = g2.cons_iter[ct];
        let waited = wg_passed_wait(
            lines,
            pcs.cons_wait_pc,
            pcs.cons_wait_bra_pc,
            pcs.cons_arr_empty_pc,
            th,
        );
        &&& th.pc == pre.threads[t].pc
        &&& waited == wg_passed_wait(
            lines,
            pcs.cons_wait_pc,
            pcs.cons_wait_bra_pc,
            pcs.cons_arr_empty_pc,
            pre.threads[t],
        )
        &&& wg_passed_wait(lines, pcs.cons_wait_pc, pcs.cons_wait_bra_pc, pcs.cons_back_bra_pc, th)
            == wg_passed_wait(
            lines,
            pcs.cons_wait_pc,
            pcs.cons_wait_bra_pc,
            pcs.cons_back_bra_pc,
            pre.threads[t],
        )
        &&& (th.pc < pcs.done_label_pc ==> plan.sym_at@[th.pc as int].matches_thread(
            wg_eval_env(ctx, plan, t, k),
            th,
        ))
        &&& wg_cons_steps(plan, post, g2, ct) == wg_cons_steps(plan, pre, g, ct)
        &&& (k < lay.trips() && waited ==> {
            let si = k % stgs;
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            post.barriers[fm].observed && match g2.slots[si as int] {
                SlotPhase::Readable { epoch, arrived } => epoch == k / stgs && !arrived[ct],
                _ => false,
            }
        })
        &&& (forall|a: int|
            0 <= a < lay.num_acc() && th.pc >= pcs.cons_hdr_pc ==> {
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                match wgmma_latest_pending(post.pending_wgmmas, wg as int, reg.id) {
                    Some(_) => true,
                    None => ideal_reg(
                        th,
                        IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
                        reg,
                    ) == ideal_reg(
                        pre.threads[t],
                        IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
                        reg,
                    ),
                }
            })
    } by {
        let t = 128 + ct;
        let k = g.cons_iter[ct];
        if post.threads[t].pc < pcs.done_label_pc {
            let sym = plan.sym_at@[post.threads[t].pc as int];
            let env = wg_eval_env(ctx, plan, t, k);
            assert(sym.matches_thread(env, pre.threads[t]));
            assert(sym.matches_thread(env, post.threads[t])) by {
                reveal(WgSymFile::matches_thread);
            };
        }
        if k < lay.trips() && wg_passed_wait(
            lines,
            pcs.cons_wait_pc,
            pcs.cons_wait_bra_pc,
            pcs.cons_arr_empty_pc,
            post.threads[t],
        ) {
            lemma_mod_bound(k as int, stgs as int);
            let si = k % stgs;
            let _ = g.slots[si as int];
        }
        assert forall|a: int|
            0 <= a < lay.num_acc() && post.threads[t].pc >= pcs.cons_hdr_pc implies {
            let reg = #[trigger] pcs.cons_acc_regs@[a];
            ideal_reg(
                post.threads[t],
                IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
                reg,
            ) == ideal_reg(
                pre.threads[t],
                IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
                reg,
            )
        } by {
            let reg = pcs.cons_acc_regs@[a];
            lemma_ideal_reg_indep_words(
                post.threads[t],
                pre.threads[t],
                post.ideal_regs[t],
                post.global_ideal,
                pre.global_ideal,
                reg,
            );
        };
    };
}

/// Frame `wg_cons_inv` when consumer threads, WGMMA queues, and `Readable` slots are preserved.
pub proof fn lemma_wg_cons_frame_unchanged(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        wg_cons_frame_pre(ctx, plan, pre, post, g, g2),
    ensures
        wg_cons_inv(ctx, plan, post, g2),
{
    hide(WgLayout::full_bar_addr);
    hide(WgLayout::slot_a_addr);
    hide(WgLayout::slot_b_addr);
    hide(WgCtx::place);
    hide(wg_acc_word_ok);
    hide(wg_branch_hist_for);
    hide(slot_laps_done);
    hide(wgmma_latest_pending);
    hide(regf32_seq_set);
    hide(wg_cons_steps);

    hide(WgLayout::trips);
    hide(WgLayout::num_acc);
    hide(wg_cursor_val);
    hide(tma_has_acquired);
    hide(wg_passed_wait);
    hide(wg_wait_pred);
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_cons_inv);
    if g2.bar_done {
        lemma_wg_cons_frame_threads(ctx, plan, pre, post, g, g2);
        let lay = plan.layout;
        let pcs = plan.pcs;
        let cth = lay.cons_threads();
        assert forall|t: int|
            #![trigger post.threads[t]]
            #![trigger pre.threads[t]]
            128 <= t < 128 + cth implies post.threads[t].pc == pre.threads[t].pc by {
            assert(post.threads[128 + (t - 128)].pc == pre.threads[128 + (t - 128)].pc);
        };
        assert forall|cwg: int|
            #![trigger g2.wgmma_k[cwg]]
            #![trigger post.threads[128 * (1 + cwg)]]
            0 <= cwg < lay.cons_wgs as int implies {
            let wg = (1 + cwg) as nat;
            let ct0 = 128 * cwg;
            let in_block = pcs.cons_wgmma_fence_pc < post.threads[128 * (wg as int)].pc
                && post.threads[128 * (wg as int)].pc <= pcs.cons_wgmma_wait_pc;
            &&& post.threads[128 * (1 + cwg) + 0int].pc == post.threads[128 * (wg as int)].pc
            &&& post.threads[128 * (wg as int)].pc == pre.threads[128 * (wg as int)].pc
            &&& (in_block <==> (exists|lt: int|
                #![trigger post.threads[128 * (1 + cwg) + lt]]
                0 <= lt < 128 && pcs.cons_wgmma_fence_pc < post.threads[128 * (1 + cwg) + lt].pc
                    <= pcs.cons_wgmma_wait_pc))
            &&& (forall|lt: int|
                #![trigger post.threads[128 * (1 + cwg) + lt]]
                #![trigger pre.threads[128 * (1 + cwg) + lt]]
                0 <= lt < 128 ==> post.threads[128 * (1 + cwg) + lt].pc == pre.threads[128 * (1
                    + cwg) + lt].pc)
            &&& (in_block ==> {
                let lo = if g2.wgmma_k[cwg] == 0 {
                    pcs.cons_wgmma_fence_pc
                } else {
                    pcs.cons_wgmma_pcs@[g2.wgmma_k[cwg] as int - 1]
                };
                let hi = if g2.wgmma_k[cwg] < lay.k_steps as nat {
                    pcs.cons_wgmma_pcs@[g2.wgmma_k[cwg] as int]
                } else if !g2.wgmma_committed[cwg] {
                    pcs.cons_commit_pc
                } else {
                    pcs.cons_wgmma_wait_pc
                };
                forall|lt: int|
                    #![trigger post.threads[128 * (1 + cwg) + lt]]
                    #![trigger g2.cons_iter[128*cwg + lt]]
                    0 <= lt < 128 ==> {
                        let th = post.threads[128 * (1 + cwg) + lt];
                        &&& g2.cons_iter[128 * cwg + lt] == g2.cons_iter[ct0]
                        &&& lo < th.pc <= hi
                        &&& (g2.wgmma_committed[cwg] <==> th.pc == pcs.cons_wgmma_wait_pc)
                    }
            })
            &&& (forall|lt: int|
                0 <= lt < 128 ==> #[trigger] wg_cons_wgmma_iter(pcs, g2, post, 128 * cwg + lt)
                    == wg_cons_wgmma_iter(pcs, g2, post, ct0))
        } by {
            assert(g.wgmma_k[cwg] <= lay.k_steps as nat);
            let wg = (1 + cwg) as nat;
            let ct0 = 128 * cwg;
            assert(0 <= ct0 < cth && 128 + ct0 == 128 * (wg as int)) by (nonlinear_arith)
                requires
                    0 <= cwg < lay.cons_wgs as int,
                    wg == (1 + cwg) as nat,
                    ct0 == 128 * cwg,
                    cth == (lay.cons_wgs as nat) * 128,
            ;
            let _ = post.threads[128 + ct0];
            assert forall|lt: int|
                #![trigger post.threads[128 * (1 + cwg) + lt]]
                #![trigger pre.threads[128 * (1 + cwg) + lt]]
                0 <= lt < 128 implies post.threads[128 * (1 + cwg) + lt].pc == pre.threads[128 * (1
                + cwg) + lt].pc by {
                let ct = 128 * cwg + lt;
                assert(0 <= ct < cth && 128 + ct == 128 * (1 + cwg) + lt) by (nonlinear_arith)
                    requires
                        0 <= cwg < lay.cons_wgs as int,
                        0 <= lt < 128,
                        ct == 128 * cwg + lt,
                        cth == (lay.cons_wgs as nat) * 128,
                ;
                let _ = post.threads[128 + ct];
            };
            if pcs.cons_wgmma_fence_pc < post.threads[128 * (wg as int)].pc && post.threads[128 * (
            wg as int)].pc <= pcs.cons_wgmma_wait_pc {
                assert(pcs.cons_wgmma_fence_pc < pre.threads[128 * (wg as int)].pc
                    <= pcs.cons_wgmma_wait_pc);
                let lo = if g.wgmma_k[cwg] == 0 {
                    pcs.cons_wgmma_fence_pc
                } else {
                    pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int - 1]
                };
                let hi = if g.wgmma_k[cwg] < lay.k_steps as nat {
                    pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int]
                } else if !g.wgmma_committed[cwg] {
                    pcs.cons_commit_pc
                } else {
                    pcs.cons_wgmma_wait_pc
                };
                assert forall|lt: int|
                    #![trigger post.threads[128 * (1 + cwg) + lt]]
                    #![trigger g2.cons_iter[128*cwg + lt]]
                    0 <= lt < 128 implies {
                    let th = post.threads[128 * (1 + cwg) + lt];
                    &&& g2.cons_iter[128 * cwg + lt] == g2.cons_iter[ct0]
                    &&& lo < th.pc <= hi
                    &&& (g2.wgmma_committed[cwg] <==> th.pc == pcs.cons_wgmma_wait_pc)
                } by {
                    let u = 128 * (1 + cwg) + lt;
                    assert(pre.threads[u].pc == post.threads[u].pc);
                    assert(lo < pre.threads[u].pc <= hi);
                    assert(g.cons_iter[128 * cwg + lt] == g.cons_iter[ct0]);
                };
                assert(post.threads[128 * (1 + cwg) + 0int] == post.threads[128 * (wg as int)]);
            }
            if exists|lt: int|
                #![trigger post.threads[128 * (1 + cwg) + lt]]
                0 <= lt < 128 && pcs.cons_wgmma_fence_pc < post.threads[128 * (1 + cwg) + lt].pc
                    <= pcs.cons_wgmma_wait_pc {
                let lt = choose|lt: int|
                    #![trigger post.threads[128 * (1 + cwg) + lt]]
                    0 <= lt < 128 && pcs.cons_wgmma_fence_pc < post.threads[128 * (1 + cwg) + lt].pc
                        <= pcs.cons_wgmma_wait_pc;
                assert(pre.threads[128 * (1 + cwg) + lt].pc == post.threads[128 * (1 + cwg)
                    + lt].pc);
            }
            assert forall|lt: int| 0 <= lt < 128 implies #[trigger] wg_cons_wgmma_iter(
                pcs,
                g2,
                post,
                128 * cwg + lt,
            ) == wg_cons_wgmma_iter(pcs, g2, post, ct0) by {
                let ct = 128 * cwg + lt;
                assert(0 <= ct < cth && 128 + ct == 128 * (1 + cwg) + lt) by (nonlinear_arith)
                    requires
                        0 <= cwg < lay.cons_wgs as int,
                        0 <= lt < 128,
                        ct == 128 * cwg + lt,
                        cth == (lay.cons_wgs as nat) * 128,
                ;
                let _ = post.threads[128 * (1 + cwg) + lt];
                assert(wg_cons_wgmma_iter(pcs, g, pre, 128 * cwg + lt) == wg_cons_wgmma_iter(
                    pcs,
                    g,
                    pre,
                    ct0,
                ));
            };
        };
        assert(wg_cons_inv(ctx, plan, post, g2));
    }
}

} // verus!
