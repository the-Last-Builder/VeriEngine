//! Per-clause framing helpers for post-`BarSync` consumer steps (`t >= 128`),
//! keeping each `wg_*_inv` opaque outside its single-clause proof for fast SMT.
pub use super::cons_frame_epi::*;
pub use super::cons_frame_slots::*;
pub use super::cons_helpers::*;
pub use super::cons_inv_intro::*;
use super::super::plan_geo::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgPlan};
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::lemma_mod_bound;
use vstd::prelude::*;

verus! {

/// Any post-BarSync consumer step preserving barrier domains, `vclock` monotonicity,
/// register-file lengths, `threads[0..128]`, `bar_epoch`, `block_branch_history`, and
/// shapes/well-formedness preserves `wg_prologue_inv`.
pub proof fn lemma_cons_frame_prologue(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        wg_prologue_inv(ctx, plan, pre, g),
        g.bar_done && g2.bar_done,
        cta_state_shapes(post, ctx.n_threads()),
        cta_threads_well_formed(post),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> {
                let th = #[trigger] post.threads[t];
                let pth = pre.threads[t];
                &&& (th == pth || (plan.pcs.bar_sync_pc < th.pc < ctx.lines().len()
                    && th.r.len() == pth.r.len() && th.rd.len() == pth.rd.len()
                    && th.f.len() == pth.f.len() && th.h.len() == pth.h.len() && th.p.len() == pth.p.len()
                    && (t < 128 ==> th.mem == ctx.mem)))
                &&& post.bar_epoch[t] == pre.bar_epoch[t]
                &&& post.block_branch_history[t] == pre.block_branch_history[t]
            },
        post.barriers.dom() == pre.barriers.dom(),
        post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock,
        forall|k: (int, nat)|
            #[trigger] post.barrier_phase_vclock.dom().contains(k)
                ==> (post.barrier_phase_vclock.get(k) == pre.barrier_phase_vclock.get(k)
                    || post.barrier_phase_vclock[k].len() == ctx.n_threads()),
        forall|u: int, r: int|
            0 <= u < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> post.vclock[u][r]
                >= pre.vclock[u][r],
    ensures
        wg_prologue_inv(ctx, plan, post, g2),
{
    reveal(wg_prologue_inv);
    let n = ctx.n_threads();
    assert forall|t: int| 0 <= t < n implies {
        let th = #[trigger] post.threads[t];
        &&& th.pc < ctx.lines().len() && th.pc > plan.pcs.bar_sync_pc
        &&& th.r.len() == ctx.p.reg_r_count as nat && th.rd.len() == ctx.p.reg_rd_count as nat
        &&& th.f.len() == ctx.p.reg_f_count as nat && th.h.len() == ctx.p.reg_h_count as nat
        &&& th.p.len() == ctx.p.reg_p_count as nat
        &&& (t < 128 ==> th.mem == ctx.mem)
        &&& post.bar_epoch[t] == 1nat
        &&& post.block_branch_history[t] == Seq::<(nat, bool)>::empty()
    } by {
        let _ = pre.threads[t];
    }
    assert forall|k: (int, nat)| #[trigger] post.barrier_phase_vclock.dom().contains(k) implies
        post.barrier_phase_vclock[k].len() == n by {
        if post.barrier_phase_vclock.get(k) == pre.barrier_phase_vclock.get(k) {
            assert(pre.barrier_phase_vclock.dom().contains(k));
        }
    }
    assert forall|t: int, addr: int|
        0 <= t < n && post.barriers.dom().contains(addr) implies #[trigger] barrier_visible_to(
        post,
        t,
        addr,
    ) by {
        assert(pre.barriers.dom().contains(addr));
        assert(barrier_visible_to(pre, t, addr));
        let owner = pre.barrier_init_owner[addr] as int;
        assert(post.vclock[t][owner] >= pre.vclock[t][owner]);
    }
}

/// Any consumer step leaving `wg_reg_cap` and `g.wg_reg_done` unchanged preserves `wg_reg_inv`.
pub proof fn lemma_cons_frame_reg(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        wg_reg_inv(ctx, plan, pre, g),
        g2.bar_done == g.bar_done,
        g2.wg_reg_done == g.wg_reg_done,
        post.wg_reg_cap == pre.wg_reg_cap,
    ensures
        wg_reg_inv(ctx, plan, post, g2),
{
    reveal(wg_reg_inv);
}

/// Any post-BarSync consumer step preserving producer threads `0..128`, producer ghost fields,
/// monotone `empty[s]` generation/vclock, and `Empty`/`Filling` slots preserves `wg_prod_inv`.
pub proof fn lemma_cons_frame_prod(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        wg_prod_inv(ctx, plan, pre, g),
        plan.layout.stages >= 2,
        g.bar_done && g2.bar_done,
        g2.prod_iter == g.prod_iter && g2.wg_reg_done.len() > 0 && g.wg_reg_done.len() > 0
            && g2.wg_reg_done[0] == g.wg_reg_done[0],
        g2.slots.len() == g.slots.len() && g.slots.len() == plan.layout.stages as nat,
        pre.wgmma_seen_fence.len() > 0 && post.wgmma_seen_fence.len() > 0
            && post.wgmma_seen_fence[0] == pre.wgmma_seen_fence[0],
        post.pending_wgmmas == pre.pending_wgmmas || (forall|pi: int|
            0 <= pi < post.pending_wgmmas.len() ==> (#[trigger] post.pending_wgmmas[pi]).warpgroup
                != 0),
        forall|t: int|
            0 <= t < 128 ==> {
                &&& (#[trigger] post.threads[t]) == pre.threads[t]
                &&& post.warp_branch_history[t] == pre.warp_branch_history[t]
                &&& post.wg_branch_history[t] == pre.wg_branch_history[t]
                &&& post.consumer_cursor[t] == pre.consumer_cursor[t]
                &&& post.vclock[t] == pre.vclock[t]
                &&& post.tma_acquired[t] == pre.tma_acquired[t]
            },
        forall|si: nat|
            si < plan.layout.stages as nat ==> {
                let em = #[trigger] plan.layout.empty_bar_addr(&ctx.l, ctx.place(), si);
                &&& post.barriers[em].generation >= pre.barriers[em].generation
                &&& (forall|ep: nat|
                    ep < pre.barriers[em].generation ==> (
                        #[trigger] post.barrier_phase_vclock[(em, ep)] == pre.barrier_phase_vclock[(em, ep)]
                    ))
                &&& (!(g.slots[si as int] is Readable) ==> (pre.barriers[em].observed ==> post.barriers[em].observed)
                    && g2.slots[si as int] == g.slots[si as int])
            },
    ensures
        wg_prod_inv(ctx, plan, post, g2),
{
    reveal(wg_prod_inv);
    assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies (#[trigger] post.pending_wgmmas[pi]).warpgroup != 0 by {
        if post.pending_wgmmas == pre.pending_wgmmas {
            assert(post.pending_wgmmas[pi] == pre.pending_wgmmas[pi]);
        }
    }
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    assert forall|t: int| 0 <= t < 128 implies {
        let th = #[trigger] post.threads[t];
        let k = g2.prod_iter[t];
        let waited = wg_passed_wait(ctx.lines(), pcs.prod_wait_pc, pcs.prod_wait_bra_pc, pcs.prod_back_bra_pc, th);
        &&& (!g2.wg_reg_done[0] <==> th.pc <= pcs.prod_dec_pc)
        &&& post.warp_branch_history[t] == wg_branch_hist_for(ctx.lines(), plan, t, th.pc, k, CollectiveScope::Warp)
        &&& post.wg_branch_history[t] == wg_branch_hist_for(ctx.lines(), plan, t, th.pc, k, CollectiveScope::Warpgroup)
        &&& if t > 0 {
            &&& k == 0
            &&& (pcs.bar_sync_pc < th.pc <= pcs.prod_leader_bra_pc
                || th.pc == pcs.prod_skip_label_pc || th.pc == pcs.prod_done_bra_pc
                || th.pc == pcs.done_label_pc || th.pc == pcs.ret_pc)
            &&& (th.pc <= pcs.prod_leader_bra_pc ==> plan.sym_at@[th.pc as int].matches_thread(wg_eval_env(ctx, plan, t, 0), th))
            &&& post.consumer_cursor[t] == Map::<int, nat>::empty()
        } else {
            &&& k <= lay.trips()
            &&& (pcs.bar_sync_pc < th.pc <= pcs.prod_done_bra_pc || th.pc == pcs.done_label_pc || th.pc == pcs.ret_pc)
            &&& (th.pc < pcs.prod_hdr_pc ==> k == 0)
            &&& (th.pc >= pcs.prod_exit_label_pc ==> k == lay.trips())
            &&& (pcs.prod_cond_bra_pc < th.pc <= pcs.prod_back_bra_pc ==> k < lay.trips())
            &&& (th.pc < pcs.prod_exit_label_pc ==> plan.sym_at@[th.pc as int].matches_thread(wg_eval_env(ctx, plan, 0, k), th))
            &&& (forall|si: nat| si < stgs ==> {
                let em = #[trigger] lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                let laps = crate::tiled::pipeline::ring_layout::slot_laps_done(k, stgs, si);
                wg_cursor_val(post.consumer_cursor[0], em) == if k < lay.trips() && si == k % stgs {
                    if laps == 0 { 0nat } else if waited { laps } else { (laps - 1) as nat }
                } else {
                    if laps == 0 { 0nat } else { (laps - 1) as nat }
                }
            })
            &&& (k < lay.trips() && waited ==> {
                let si = k % stgs;
                let ep = k / stgs;
                let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
                &&& post.barriers[em].generation >= ep
                &&& (th.pc <= pcs.prod_tma_a_pc ==> post.barriers[em].observed)
                &&& (ep > 0 ==> tma_has_acquired(post.tma_acquired[0], fm, (ep - 1) as nat)
                    && (forall|u: int| 0 <= u < ctx.n_threads()
                        ==> post.vclock[0][u] >= post.barrier_phase_vclock[(em, (ep - 1) as nat)][u]))
                &&& (th.pc <= pcs.prod_tma_a_pc ==> g2.slots[si as int] == (SlotPhase::Empty { epoch: ep }))
                &&& (th.pc == pcs.prod_tma_b_pc ==> match g2.slots[si as int] {
                    SlotPhase::Filling { epoch, a_issued, b_issued, tx_funded, .. } =>
                        epoch == ep && a_issued && !b_issued && !tx_funded,
                    _ => false,
                })
                &&& (th.pc == pcs.prod_tx_pc ==> match g2.slots[si as int] {
                    SlotPhase::Filling { epoch, a_issued, b_issued, tx_funded, .. } =>
                        epoch == ep && a_issued && b_issued && !tx_funded,
                    _ => false,
                })
            })
        }
    } by {
        assert(post.threads[t] == pre.threads[t]);
        if t == 0 {
            let k0 = g.prod_iter[0];
            let waited = wg_passed_wait(ctx.lines(), pcs.prod_wait_pc, pcs.prod_wait_bra_pc, pcs.prod_back_bra_pc, pre.threads[0]);
            if k0 < lay.trips() && waited {
                let si = k0 % stgs;
                let ep = k0 / stgs;
                lemma_mod_bound(k0 as int, stgs as int);
                let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                assert(post.barriers[em].generation >= pre.barriers[em].generation);
                if ep > 0 {
                    assert(post.barrier_phase_vclock[(em, (ep - 1) as nat)] == pre.barrier_phase_vclock[(em, (ep - 1) as nat)]);
                }
            }
        }
    }
}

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
        let o = if i == n - 1 { j } else { i };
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
            && g2.wgmma_committed == g.wgmma_committed && g2.acc_words == g.acc_words && g2.wg_reg_done == g.wg_reg_done,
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
            &&& pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc < pcs.cons_wait_pc
            &&& pcs.cons_wait_pc < pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc < pcs.cons_commit_pc < pcs.cons_wgmma_wait_pc < pcs.cons_arr_empty_pc
            &&& pcs.cons_arr_empty_pc < pcs.cons_back_bra_pc < pcs.cons_exit_label_pc < pcs.done_label_pc < pcs.ret_pc
            &&& pcs.cons_wgmma_pcs@.len() == lay.k_steps as nat
            &&& (forall|ks: int| 0 <= ks < lay.k_steps as int
                ==> pcs.cons_wgmma_fence_pc < (#[trigger] pcs.cons_wgmma_pcs@[ks]) < pcs.cons_commit_pc)
            &&& k < lay.trips() && pre.threads[t].pc == pcs.cons_arr_empty_pc as nat
            &&& plan.sym_at@[pcs.cons_arr_empty_pc as int + 1] == plan.sym_at@[pcs.cons_arr_empty_pc as int]
            &&& post.threads == pre.threads.update(t, spec_with_pc(pre.threads[t], pcs.cons_arr_empty_pc as nat + 1))
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            &&& post.consumer_cursor == pre.consumer_cursor && post.tma_acquired == pre.tma_acquired
            &&& post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence == pre.wgmma_seen_fence
            &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f && post.next_wgmma_group == pre.next_wgmma_group
            &&& (forall|s2: nat| s2 < stgs ==> {
                let f2 = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), s2);
                post.barriers[f2] == pre.barriers[f2]
            })
            &&& match g.slots[si as int] {
                SlotPhase::Readable { epoch, arrived } => {
                    let rem = wg_count_false(arrived);
                    let arrived2 = arrived.update(ct, true);
                    &&& epoch == ep && arrived.len() == lay.cons_threads() && !arrived[ct] && rem > 0
                    &&& (rem > 1 ==> g2.slots == g.slots.update(si as int, SlotPhase::Readable { epoch: ep, arrived: arrived2 }))
                    &&& (rem == 1 ==> g2.slots == g.slots.update(si as int, SlotPhase::Empty { epoch: ep + 1 })
                        && (forall|ct2: int| 0 <= ct2 < lay.cons_threads() ==> arrived2[ct2]))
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
        && (forall|ct2: int| 0 <= ct2 < lay.cons_threads() ==> (#[trigger] g.acc_words[ct2]).len() == lay.num_acc())
        && (forall|pi: int| 0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs())) by {
        reveal(wg_cons_inv);
    }
    assert forall|cwg2: int| #![trigger g2.wgmma_k[cwg2]] 0 <= cwg2 < lay.cons_wgs as int implies
        wg_cons_wg_ok(ctx, plan, post, g2, cwg2) by {
        assert forall|lt: int| 0 <= lt < 128 implies {
            let pth = pre.threads[128 * (1 + cwg2) + lt];
            let qth = #[trigger] post.threads[128 * (1 + cwg2) + lt];
            &&& ((pcs.cons_wgmma_fence_pc < qth.pc && qth.pc <= pcs.cons_wgmma_wait_pc)
                <==> (pcs.cons_wgmma_fence_pc < pth.pc && pth.pc <= pcs.cons_wgmma_wait_pc))
            &&& (pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2)].pc
                && pre.threads[128 * (1 + cwg2)].pc <= pcs.cons_wgmma_wait_pc
                ==> qth == pth && g2.cons_iter[128 * cwg2 + lt] == g.cons_iter[128 * cwg2 + lt])
        } by {
            let ct2 = 128 * cwg2 + lt;
            assert(0 <= ct2 < lay.cons_threads() && 128 + ct2 == 128 * (1 + cwg2) + lt && 128 + ct2 < pre.threads.len());
            if ct2 == ct {
                assert(128 + ct == t);
                if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2)].pc
                    && pre.threads[128 * (1 + cwg2)].pc <= pcs.cons_wgmma_wait_pc {
                    lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg2);
                    if g.wgmma_k[cwg2] < lay.k_steps as nat {
                        assert(pcs.cons_wgmma_pcs@[g.wgmma_k[cwg2] as int] < pcs.cons_commit_pc);
                    }
                    assert(pre.threads[128 * (1 + cwg2) + lt].pc <= pcs.cons_wgmma_wait_pc);
                }
            }
        }
        assert forall|lt: int| 0 <= lt < 128 implies
            (#[trigger] wg_cons_wgmma_iter(pcs, g2, post, 128 * cwg2 + lt)) == wg_cons_wgmma_iter(pcs, g, pre, 128 * cwg2 + lt) by {
            let ct2 = 128 * cwg2 + lt;
            assert(0 <= ct2 < lay.cons_threads() && 128 + ct2 == 128 * (1 + cwg2) + lt && 128 + ct2 < pre.threads.len());
        }
        lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg2);
    }
    assert forall|ct2: int| #![trigger post.threads[128 + ct2]] 0 <= ct2 < lay.cons_threads() implies
        wg_cons_thread_ok(ctx, plan, post, g2, ct2) by {
        reveal(wg_cons_inv);
        assert(0 <= 128 + ct2 < pre.threads.len());
        lemma_mod_bound(k as int, stgs as int);
        if ct2 == ct {
            assert(128 + ct == t && pre.threads[128 + ct] == pre.threads[t]);
            assert(post.threads[t].pc == pcs.cons_arr_empty_pc as nat + 1 && post.threads[t].pc != pcs.cons_wait_bra_pc as nat);
            assert(!wg_passed_wait(ctx.lines(), pcs.cons_wait_pc, pcs.cons_wait_bra_pc, pcs.cons_arr_empty_pc, post.threads[t]));
            assert(wg_passed_wait(ctx.lines(), pcs.cons_wait_pc, pcs.cons_wait_bra_pc, pcs.cons_back_bra_pc, post.threads[t]));
            assert(plan.sym_at@[post.threads[t].pc as int].matches_thread(wg_eval_env(ctx, plan, t, k), post.threads[t])) by {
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
            if k2 < lay.trips() && wg_passed_wait(ctx.lines(), pcs.cons_wait_pc, pcs.cons_wait_bra_pc, pcs.cons_arr_empty_pc, th2) {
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
