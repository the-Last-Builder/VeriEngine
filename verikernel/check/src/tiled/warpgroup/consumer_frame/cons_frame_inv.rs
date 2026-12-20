//! Preservation of the prologue, register and producer invariants.
use super::super::plan_geo::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgPlan};
pub use super::cons_arrival::*;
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
                &&& (th == pth || (plan.pcs.bar_sync_pc < th.pc < ctx.lines().len() && th.r.len()
                    == pth.r.len() && th.rd.len() == pth.rd.len() && th.f.len() == pth.f.len()
                    && th.h.len() == pth.h.len() && th.p.len() == pth.p.len() && (t < 128 ==> th.mem
                    == ctx.mem)))
                &&& post.bar_epoch[t] == pre.bar_epoch[t]
                &&& post.block_branch_history[t] == pre.block_branch_history[t]
            },
        post.barriers.dom() == pre.barriers.dom(),
        post.barrier_init_owner == pre.barrier_init_owner,
        (forall|a: int|
            pre.barriers.dom().contains(a) ==> #[trigger] post.barrier_released.get(a)
                == pre.barrier_released.get(a)),
        (forall|a: int|
            pre.barriers.dom().contains(a) ==> #[trigger] post.barrier_release_clock.get(a)
                == pre.barrier_release_clock.get(a)),
        forall|k: (int, nat)| #[trigger]
            post.barrier_phase_vclock.dom().contains(k) ==> (post.barrier_phase_vclock.get(k)
                == pre.barrier_phase_vclock.get(k) || post.barrier_phase_vclock[k].len()
                == ctx.n_threads()),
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
    assert forall|k: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(k) implies post.barrier_phase_vclock[k].len()
        == n by {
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
        assert(post.barrier_released.get(addr) == pre.barrier_released.get(addr));
        assert(post.barrier_release_clock.get(addr) == pre.barrier_release_clock.get(addr));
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
                    ep < pre.barriers[em].generation ==> (#[trigger] post.barrier_phase_vclock[(
                        em,
                        ep,
                    )] == pre.barrier_phase_vclock[(em, ep)]))
                &&& (!(g.slots[si as int] is Readable) ==> (pre.barriers[em].observed
                    ==> post.barriers[em].observed) && g2.slots[si as int] == g.slots[si as int])
            },
    ensures
        wg_prod_inv(ctx, plan, post, g2),
{
    reveal(wg_prod_inv);
    assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies (
    #[trigger] post.pending_wgmmas[pi]).warpgroup != 0 by {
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
        let waited = wg_passed_wait(
            ctx.lines(),
            pcs.prod_wait_pc,
            pcs.prod_wait_bra_pc,
            pcs.prod_back_bra_pc,
            th,
        );
        &&& (!g2.wg_reg_done[0] <==> th.pc <= pcs.prod_dec_pc)
        &&& post.warp_branch_history[t] == wg_branch_hist_for(
            ctx.lines(),
            plan,
            t,
            th.pc,
            k,
            CollectiveScope::Warp,
        )
        &&& post.wg_branch_history[t] == wg_branch_hist_for(
            ctx.lines(),
            plan,
            t,
            th.pc,
            k,
            CollectiveScope::Warpgroup,
        )
        &&& if t > 0 {
            &&& k == 0
            &&& (pcs.bar_sync_pc < th.pc <= pcs.prod_leader_bra_pc || th.pc
                == pcs.prod_skip_label_pc || th.pc == pcs.prod_done_bra_pc || th.pc
                == pcs.done_label_pc || th.pc == pcs.ret_pc)
            &&& (th.pc <= pcs.prod_leader_bra_pc ==> plan.sym_at@[th.pc as int].matches_thread(
                wg_eval_env(ctx, plan, t, 0),
                th,
            ))
            &&& post.consumer_cursor[t] == Map::<int, nat>::empty()
        } else {
            &&& k <= lay.trips()
            &&& (pcs.bar_sync_pc < th.pc <= pcs.prod_done_bra_pc || th.pc == pcs.done_label_pc
                || th.pc == pcs.ret_pc)
            &&& (th.pc < pcs.prod_hdr_pc ==> k == 0)
            &&& (th.pc >= pcs.prod_exit_label_pc ==> k == lay.trips())
            &&& (pcs.prod_cond_bra_pc < th.pc <= pcs.prod_back_bra_pc ==> k < lay.trips())
            &&& (th.pc < pcs.prod_exit_label_pc ==> plan.sym_at@[th.pc as int].matches_thread(
                wg_eval_env(ctx, plan, 0, k),
                th,
            ))
            &&& (forall|si: nat|
                si < stgs ==> {
                    let em = #[trigger] lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                    let laps = crate::tiled::pipeline::ring_layout::slot_laps_done(k, stgs, si);
                    wg_cursor_val(post.consumer_cursor[0], em) == if k < lay.trips() && si == k
                        % stgs {
                        if laps == 0 {
                            0nat
                        } else if waited {
                            laps
                        } else {
                            (laps - 1) as nat
                        }
                    } else {
                        if laps == 0 {
                            0nat
                        } else {
                            (laps - 1) as nat
                        }
                    }
                })
            &&& (k < lay.trips() && waited ==> {
                let si = k % stgs;
                let ep = k / stgs;
                let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
                &&& post.barriers[em].generation >= ep
                &&& (th.pc <= pcs.prod_tma_a_pc ==> post.barriers[em].observed)
                &&& (ep > 0 ==> tma_has_acquired(post.tma_acquired[0], fm, (ep - 1) as nat) && (
                forall|u: int|
                    0 <= u < ctx.n_threads() ==> post.vclock[0][u] >= post.barrier_phase_vclock[(
                        em,
                        (ep - 1) as nat,
                    )][u]))
                &&& (th.pc <= pcs.prod_tma_a_pc ==> g2.slots[si as int] == (SlotPhase::Empty {
                    epoch: ep,
                }))
                &&& (th.pc == pcs.prod_tma_b_pc ==> match g2.slots[si as int] {
                    SlotPhase::Filling { epoch, a_issued, b_issued, tx_funded, .. } => epoch == ep
                        && a_issued && !b_issued && !tx_funded,
                    _ => false,
                })
                &&& (th.pc == pcs.prod_tx_pc ==> match g2.slots[si as int] {
                    SlotPhase::Filling { epoch, a_issued, b_issued, tx_funded, .. } => epoch == ep
                        && a_issued && b_issued && !tx_funded,
                    _ => false,
                })
            })
        }
    } by {
        assert(post.threads[t] == pre.threads[t]);
        if t == 0 {
            let k0 = g.prod_iter[0];
            let waited = wg_passed_wait(
                ctx.lines(),
                pcs.prod_wait_pc,
                pcs.prod_wait_bra_pc,
                pcs.prod_back_bra_pc,
                pre.threads[0],
            );
            if k0 < lay.trips() && waited {
                let si = k0 % stgs;
                let ep = k0 / stgs;
                lemma_mod_bound(k0 as int, stgs as int);
                let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                assert(post.barriers[em].generation >= pre.barriers[em].generation);
                if ep > 0 {
                    assert(post.barrier_phase_vclock[(em, (ep - 1) as nat)]
                        == pre.barrier_phase_vclock[(em, (ep - 1) as nat)]);
                }
            }
        }
    }
}

} // verus!
