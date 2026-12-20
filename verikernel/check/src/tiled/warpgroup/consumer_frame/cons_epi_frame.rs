//! Universal non-epilogue (`wg_prologue_inv`..`wg_cons_inv`) framing helper for all
//! consumer epilogue steps (`cons_exit_label_pc < pc < done_label_pc`, `<= 6` args/fn).
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
use super::cons_frame_inv::*;
use super::cons_frame_slots::*;
use super::cons_inv_intro::*;
use super::cons_slot_intro::*;
use super::cons_wgmma_sync::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Bundled conditions under which any consumer epilogue step preserves clauses 1-5
/// (`wg_prologue_inv`, `wg_reg_inv`, `wg_slots_inv`, `wg_prod_inv`, `wg_cons_inv`).
pub open spec fn cons_epi_frame_ok(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
) -> bool {
    let lay = plan.layout;
    let pcs = plan.pcs;
    let n = ctx.n_threads();
    let stgs = lay.stages as nat;
    &&& g.bar_done && g2.bar_done
    &&& g2.wg_reg_done == g.wg_reg_done && g2.slots == g.slots && g2.prod_iter == g.prod_iter
    &&& g2.cons_iter == g.cons_iter && g2.wgmma_k == g.wgmma_k
    &&& g2.wgmma_committed == g.wgmma_committed && g2.acc_words == g.acc_words
    &&& cta_state_shapes(post, n) && cta_threads_well_formed(post)
    &&& post.pending_loads == pre.pending_loads && post.pending_wgmmas == pre.pending_wgmmas
    &&& post.wg_reg_cap == pre.wg_reg_cap && post.ideal_regs == pre.ideal_regs
    &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.next_wgmma_group
        == pre.next_wgmma_group
    &&& post.barriers.dom() == pre.barriers.dom()
    &&& post.barrier_init_owner == pre.barrier_init_owner
    &&& (forall|a: int|
        pre.barriers.dom().contains(a) ==> #[trigger] post.barrier_released.get(a)
            == pre.barrier_released.get(a))
    &&& (forall|a: int|
        pre.barriers.dom().contains(a) ==> #[trigger] post.barrier_release_clock.get(a)
            == pre.barrier_release_clock.get(a))
    &&& post.bar_epoch == pre.bar_epoch
    &&& post.block_branch_history == pre.block_branch_history
    &&& post.warp_branch_history == pre.warp_branch_history
    &&& post.wg_branch_history == pre.wg_branch_history
    &&& (forall|k: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(k) ==> (post.barrier_phase_vclock.get(k)
            == pre.barrier_phase_vclock.get(k) || post.barrier_phase_vclock[k].len() == n))
    &&& (forall|u: int|
        0 <= u < 128 ==> post.threads[u] == pre.threads[u] && post.vclock[u] == pre.vclock[u]
            && post.tma_acquired[u] == pre.tma_acquired[u] && post.consumer_cursor[u]
            == pre.consumer_cursor[u])
    &&& (forall|u: int, r: int| 0 <= u < n && 0 <= r < n ==> post.vclock[u][r] >= pre.vclock[u][r])
    &&& (forall|u: int, mb: int|
        0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(mb)
            ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
            >= pre.tma_acquired[u][mb])
    &&& (forall|si: nat|
        si < stgs ==> {
            let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            &&& post.barriers[fm] == pre.barriers[fm] && post.barriers[em] == pre.barriers[em]
            &&& (forall|ep: nat| #[trigger]
                post.barrier_phase_vclock.get((em, ep)) == pre.barrier_phase_vclock.get((em, ep))
                    && post.barrier_phase_tma.get((em, ep)) == pre.barrier_phase_tma.get((em, ep)))
            &&& (forall|ct: int|
                0 <= ct < lay.cons_threads() ==> (#[trigger] post.consumer_cursor[128 + ct]).get(fm)
                    == pre.consumer_cursor[128 + ct].get(fm))
            &&& (forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) ==> {
                    &&& (#[trigger] post.smem.get(a)) == pre.smem.get(a)
                    &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                    &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                    &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                    &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                    &&& post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
                })
        })
    &&& (forall|ct: int|
        0 <= ct < lay.cons_threads() ==> {
            let pth = pre.threads[128 + ct];
            let qth = #[trigger] post.threads[128 + ct];
            qth == pth || (pcs.cons_exit_label_pc < pth.pc < pcs.done_label_pc
                && pcs.cons_exit_label_pc < qth.pc <= pcs.done_label_pc && qth.r.len()
                == pth.r.len() && qth.rd.len() == pth.rd.len() && qth.f == pth.f && qth.h.len()
                == pth.h.len() && qth.p.len() == pth.p.len() && (qth.pc < pcs.done_label_pc
                ==> plan.sym_at@[qth.pc as int].matches_thread(
                wg_eval_env(ctx, plan, 128 + ct, lay.trips()),
                qth,
            )))
        })
    &&& (forall|cwg: int|
        0 <= cwg < lay.cons_wgs as int && pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc
            && pre.threads[128 * (1 + cwg)].pc <= pcs.cons_wgmma_wait_pc
            ==> #[trigger] post.wgmma_unfenced_f[1 + cwg] == pre.wgmma_unfenced_f[1 + cwg])
}

/// Preserves clauses 1-5 (`wg_prologue_inv`, `wg_reg_inv`, `wg_slots_inv`, `wg_prod_inv`, `wg_cons_inv`)
/// across any consumer epilogue step satisfying `cons_epi_frame_ok`.
pub proof fn lemma_cons_epi_frame_base(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        cons_epi_frame_ok(ctx, plan, pre, post, g, g2),
    ensures
        wg_prologue_inv(ctx, plan, post, g2),
        wg_reg_inv(ctx, plan, post, g2),
        wg_slots_inv(ctx, plan, post, g2),
        wg_prod_inv(ctx, plan, post, g2),
        wg_cons_inv(ctx, plan, post, g2),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let n = ctx.n_threads();
    let stgs = lay.stages as nat;
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_slots_inv(
        ctx,
        plan,
        pre,
        g,
    ) && wg_prod_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g)) by {
        reveal(wg_cta_inv);
    }
    assert(cta_state_shapes(pre, n) && g.wg_reg_done.len() == lay.n_wgs() && g.slots.len() == stgs)
        by {
        reveal(wg_prologue_inv);
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
    }
    assert forall|t: int| 0 <= t < n implies {
        let th = #[trigger] post.threads[t];
        let pth = pre.threads[t];
        (th == pth || (pcs.bar_sync_pc < th.pc < ctx.lines().len() && th.r.len() == pth.r.len()
            && th.rd.len() == pth.rd.len() && th.f.len() == pth.f.len() && th.h.len() == pth.h.len()
            && th.p.len() == pth.p.len() && (t < 128 ==> th.mem == ctx.mem)))
    } by {
        if t >= 128 {
            let ct = t - 128;
            assert(128 + ct == t && post.threads[128 + ct] == post.threads[t]);
        }
    }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_reg(ctx, plan, pre, post, g, g2);
    assert(wg_slots_inv(ctx, plan, post, g2)) by {
        assert forall|si: nat|
            #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), si)]
            si < stgs implies wg_slot_one_ok(ctx, plan, post, g2, si) by {
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            assert forall|ct: int| 0 <= ct < lay.cons_threads() implies slot_laps_done(
                wg_cons_done_k(pcs, g2, post, ct),
                stgs,
                si,
            ) == slot_laps_done(wg_cons_done_k(pcs, g, pre, ct), stgs, si) by {
                assert(wg_cons_done_k(pcs, g2, post, ct) == wg_cons_done_k(pcs, g, pre, ct));
            }
            lemma_cons_slot_one_preserved(ctx, plan, pre, post, g, g2, si);
        }
        lemma_cons_pending_loads_preserved(ctx, plan, pre, post, g, g2);
        lemma_wg_slots_inv_intro(ctx, plan, post, g2);
    }
    assert forall|si: nat| si < stgs implies {
        let em = #[trigger] lay.empty_bar_addr(&ctx.l, ctx.place(), si);
        &&& post.barriers[em] == pre.barriers[em]
        &&& g2.slots[si as int] == g.slots[si as int]
        &&& (forall|ep: nat|
            ep < pre.barriers[em].generation ==> #[trigger] post.barrier_phase_vclock[(em, ep)]
                == pre.barrier_phase_vclock[(em, ep)])
    } by {
        reveal(wg_slots_inv);
        let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
        assert forall|ep: nat|
            ep < pre.barriers[em].generation implies #[trigger] post.barrier_phase_vclock[(em, ep)]
            == pre.barrier_phase_vclock[(em, ep)] by {
            assert(pre.barrier_phase_vclock.dom().contains((em, ep)));
            assert(post.barrier_phase_vclock.get((em, ep)) == pre.barrier_phase_vclock.get(
                (em, ep),
            ));
        }
    }
    assert forall|t: int| 0 <= t < 128 implies {
        &&& (#[trigger] post.threads[t]) == pre.threads[t]
        &&& post.warp_branch_history[t] == pre.warp_branch_history[t]
        &&& post.wg_branch_history[t] == pre.wg_branch_history[t]
        &&& post.consumer_cursor[t] == pre.consumer_cursor[t]
        &&& post.vclock[t] == pre.vclock[t]
        &&& post.tma_acquired[t] == pre.tma_acquired[t]
    } by {}
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g2);
    assert(wg_cons_inv(ctx, plan, post, g2)) by {
        assert(g.cons_iter.len() == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat
            && g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len()
            == lay.cons_threads() && (forall|ct: int|
            0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc())
            && (forall|pi: int|
            0 <= pi < post.pending_wgmmas.len() ==> 1 <= (
            #[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs())) by {
            reveal(wg_cons_inv);
        }
        assert forall|cwg: int|
            #![trigger g2.wgmma_k[cwg]]
            0 <= cwg < lay.cons_wgs as int implies wg_cons_wg_ok(ctx, plan, post, g2, cwg) by {
            let wg = (1 + cwg) as nat;
            assert forall|lt: int| 0 <= lt < 128 implies {
                let pth = pre.threads[128 * (1 + cwg) + lt];
                let qth = #[trigger] post.threads[128 * (1 + cwg) + lt];
                &&& ((pcs.cons_wgmma_fence_pc < qth.pc && qth.pc <= pcs.cons_wgmma_wait_pc) <==> (
                pcs.cons_wgmma_fence_pc < pth.pc && pth.pc <= pcs.cons_wgmma_wait_pc))
                &&& (pcs.cons_wgmma_fence_pc < pre.threads[128 * (wg as int)].pc && pre.threads[128
                    * (wg as int)].pc <= pcs.cons_wgmma_wait_pc ==> qth == pth && g2.cons_iter[128
                    * cwg + lt] == g.cons_iter[128 * cwg + lt])
            } by {
                let ct = 128 * cwg + lt;
                assert(128 + ct == 128 * (1 + cwg) + lt && post.threads[128 + ct]
                    == post.threads[128 * (1 + cwg) + lt]);
                if pcs.cons_wgmma_fence_pc < pre.threads[128 * (wg as int)].pc && pre.threads[128
                    * (wg as int)].pc <= pcs.cons_wgmma_wait_pc {
                    lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
                    if g.wgmma_k[cwg] < lay.k_steps as nat {
                        let _ = pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int];
                    }
                    assert(pre.threads[128 * (1 + cwg) + lt].pc <= pcs.cons_wgmma_wait_pc);
                }
            }
            assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] wg_cons_wgmma_iter(
                pcs,
                g2,
                post,
                128 * cwg + lt,
            )) == wg_cons_wgmma_iter(pcs, g, pre, 128 * cwg + lt) by {
                let ct = 128 * cwg + lt;
                assert(128 + ct == 128 * (1 + cwg) + lt && post.threads[128 + ct]
                    == post.threads[128 * (1 + cwg) + lt]);
            }
            lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg);
        }
        assert forall|ct: int|
            #![trigger post.threads[128 + ct]]
            0 <= ct < lay.cons_threads() implies wg_cons_thread_ok(ctx, plan, post, g2, ct) by {
            reveal(wg_cons_inv);
            let pth = pre.threads[128 + ct];
            let qth = post.threads[128 + ct];
            let _ = pre.threads[128 + ct];
            if qth != pth {
                assert(g.cons_iter[ct] == lay.trips());
                assert forall|si: nat| si < stgs implies {
                    let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                    wg_cursor_val(post.consumer_cursor[128 + ct], fm) == wg_cursor_val(
                        pre.consumer_cursor[128 + ct],
                        fm,
                    )
                } by {
                    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
                    assert(post.consumer_cursor[128 + ct].get(fm) == pre.consumer_cursor[128
                        + ct].get(fm));
                }
                assert forall|a: int| 0 <= a < lay.num_acc() implies {
                    let reg = #[trigger] pcs.cons_acc_regs@[a];
                    let iv_post = IdealValues {
                        regs: post.ideal_regs[128 + ct],
                        words: post.global_ideal,
                    };
                    let iv_pre = IdealValues {
                        regs: pre.ideal_regs[128 + ct],
                        words: pre.global_ideal,
                    };
                    ideal_reg(qth, iv_post, reg) == ideal_reg(pth, iv_pre, reg)
                } by {}
            } else {
                assert forall|a: int| 0 <= a < lay.num_acc() implies {
                    let reg = #[trigger] pcs.cons_acc_regs@[a];
                    let iv_post = IdealValues {
                        regs: post.ideal_regs[128 + ct],
                        words: post.global_ideal,
                    };
                    let iv_pre = IdealValues {
                        regs: pre.ideal_regs[128 + ct],
                        words: pre.global_ideal,
                    };
                    ideal_reg(qth, iv_post, reg) == ideal_reg(pth, iv_pre, reg)
                } by {}
            }
        }
        lemma_wg_cons_inv_intro(ctx, plan, post, g2);
    }
}

} // verus!
