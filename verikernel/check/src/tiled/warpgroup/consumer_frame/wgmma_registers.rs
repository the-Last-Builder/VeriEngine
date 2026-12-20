//! Register allocation across a consumer warpgroup.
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

/// `SetMaxNReg(inc)` existence once WG 0 has released registers (`g.wg_reg_done[0] == true`),
/// and blocking wait-safety (`spec_setmaxnreg_inc_wait_safe`) for any `wg_cta_inv` state.
pub proof fn lemma_cons_setmaxnreg_inc_ready(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    wg: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == plan.pcs.cons_inc_pc,
    ensures
        spec_setmaxnreg_inc_wait_safe(
            &ctx.l,
            ctx.lines(),
            pre,
            ctx.n_threads(),
            wg,
            plan.pcs.cons_inc_pc as nat,
        ),
        g.wg_reg_done[0] ==> exists|post: CtaState| #[trigger]
            cta_step_warpgroup(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                pre,
                post,
                wg,
                plan.pcs.cons_inc_pc as nat,
            ),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let d = wg_sync_desc(ctx, wg, pcs.cons_inc_pc as nat);
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_cons_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && pre.threads.len() % 128 == 0
        && !pre.wg_reg_cap.dom().contains(wg as nat) && g.wg_reg_done.len() == lay.n_wgs() && (
    forall|t: int|
        128 * wg <= t < 128 * wg + 128 ==> (#[trigger] pre.threads[t]).pc == pcs.cons_inc_pc
            && pre.wg_branch_history[t] == pre.wg_branch_history[128 * wg])) by {
        reveal(wg_prologue_inv);
        reveal(wg_reg_inv);
        reveal(wg_cons_inv);
        assert(128 + 128 * (wg - 1) == 128 * wg && pre.threads[128 * wg + 0] == pre.threads[128
            * wg]);
        let _ = pre.threads[128 + 128 * (wg - 1)];
        assert forall|t: int| 128 * wg <= t < 128 * wg + 128 implies (#[trigger] pre.threads[t]).pc
            == pcs.cons_inc_pc && pre.wg_branch_history[t] == pre.wg_branch_history[128 * wg] by {
            let lt = t - 128 * wg;
            assert(pre.threads[128 * wg + lt] == pre.threads[t] && pre.threads[128 * wg + 0]
                == pre.threads[128 * wg]);
            assert(128 + (128 * (wg - 1) + lt) == t && 128 + (128 * (wg - 1)) == 128 * wg);
            assert(pre.threads[128 + (128 * (wg - 1) + lt)].pc == pcs.cons_inc_pc);
            assert(pre.threads[128 + (128 * (wg - 1))].pc == pcs.cons_inc_pc);
            assert(g.cons_iter[128 * (wg - 1) + lt] == 0 && g.cons_iter[128 * (wg - 1)] == 0);
            reveal(expected_branch_hist);
        }
    }
    assert(ctx.lines()[pcs.cons_inc_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::SetMaxNReg { regs: lay.cons_regs, is_inc: true },
    })) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    lemma_wg_model_setmaxnreg_inc(d, pre, lay.cons_regs);
    if g.wg_reg_done[0] {
        let next_cap = pre.wg_reg_cap.insert(wg as nat, lay.cons_regs as nat);
        assert(next_cap.get(0nat) == Some(lay.prod_regs as nat) && (forall|w2: nat|
            1 <= w2 < lay.n_wgs() ==> #[trigger] spec_wg_regs(next_cap, w2, lay.base_regs as nat)
                <= lay.cons_regs as nat)) by {
            reveal(wg_reg_inv);
            reveal(spec_wg_regs);
        }
        lemma_wg_reg_sum_bound(
            next_cap,
            lay.n_wgs(),
            lay.base_regs as nat,
            lay.prod_regs as nat,
            lay.cons_regs as nat,
        );
        assert((ctx.n_threads() / 128) as nat == lay.n_wgs());
        assert(128 * (lay.prod_regs as nat) + 128 * (lay.cons_wgs as nat) * (lay.cons_regs as nat)
            <= lay.n_wgs() * 128 * (lay.base_regs as nat) && lay.n_wgs() * 128 * (
        lay.base_regs as nat) <= spec_cta_reg_budget(ctx.l.target_arch)) by {
            reveal(wg_plan_valid);
            reveal(wg_layout_valid);
            assert(128 * (lay.prod_regs as int) + 128 * (lay.cons_wgs as int) * (
            lay.cons_regs as int) <= (1 + (lay.cons_wgs as int)) * 128 * (lay.base_regs as int))
                by (nonlinear_arith)
                requires
                    (lay.cons_wgs as int) * ((lay.cons_regs - lay.base_regs) as int) <= ((
                    lay.base_regs - lay.prod_regs) as int),
                    lay.prod_regs < lay.base_regs && lay.base_regs < lay.cons_regs,
            ;
            assert(lay.n_wgs() * 128 * (lay.base_regs as nat) == (spec_split_initial_cta_regs(
                lay.reg_split(&ctx.l),
            ) as nat)) by (nonlinear_arith)
                requires
                    lay.n_wgs() == (1 + lay.cons_wgs) as nat,
            ;
        }
    }
}

/// Preservation of `wg_cta_inv` across Consumer WG `wg`'s `SetMaxNReg { regs: cons_regs, is_inc: true }`.
#[verifier::rlimit(40)]
#[verifier::rlimit(35)]
pub proof fn lemma_cons_setmaxnreg_inc_step(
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
            plan.pcs.cons_inc_pc as nat,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
        g2 == (WgGhost { wg_reg_done: g.wg_reg_done.update(wg, true), ..g }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let d = wg_sync_desc(ctx, wg, pcs.cons_inc_pc as nat);
    let leader = 128 * wg;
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
    assert(cta_state_shapes(pre, ctx.n_threads()) && pre.threads.len() % 128 == 0
        && !pre.wg_reg_cap.dom().contains(wg as nat) && g.wg_reg_done.len() == lay.n_wgs()
        && g.slots.len() == lay.stages as nat && g.cons_iter.len() == lay.cons_threads()
        && g.wgmma_k.len() == lay.cons_wgs as nat && g.wgmma_committed.len() == lay.cons_wgs as nat
        && g.acc_words.len() == lay.cons_threads() && (forall|ct: int|
        0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc()) && (
    forall|t: int|
        leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == pcs.cons_inc_pc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader])) by {
        reveal(wg_prologue_inv);
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
        reveal(wg_cons_inv);
        reveal(cta_step_warpgroup);
        assert(128 + 128 * (wg - 1) == leader && pre.threads.subrange(leader, leader + 128)[0]
            == pre.threads[leader]);
        assert(pre.threads[leader].pc == pcs.cons_inc_pc && (128 * (wg - 1)) / 128 == wg - 1
            && !g.wg_reg_done[wg]);
        let _ = pre.threads[128 + 128 * (wg - 1)];
        assert forall|t: int| leader <= t < leader + 128 implies (#[trigger] pre.threads[t]).pc
            == pcs.cons_inc_pc && pre.wg_branch_history[t] == pre.wg_branch_history[leader] by {
            let lt = t - leader;
            assert(pre.threads.subrange(leader, leader + 128)[lt] == pre.threads[t]);
            assert(128 + (128 * (wg - 1) + lt) == t && 128 + (128 * (wg - 1)) == leader);
            assert(pre.threads[128 + (128 * (wg - 1) + lt)].pc == pcs.cons_inc_pc);
            assert(pre.threads[128 + (128 * (wg - 1))].pc == pcs.cons_inc_pc);
            assert(g.cons_iter[128 * (wg - 1) + lt] == 0 && g.cons_iter[128 * (wg - 1)] == 0);
            reveal(expected_branch_hist);
        }
    }
    assert(ctx.lines()[pcs.cons_inc_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::SetMaxNReg { regs: lay.cons_regs, is_inc: true },
    }) && plan.sym_at@[pcs.cons_inc_pc as int + 1] == plan.sym_at@[pcs.cons_inc_pc as int]) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    lemma_wg_model_setmaxnreg_inc(d, pre, lay.cons_regs);
    assert(cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc));
    let g2 = WgGhost { wg_reg_done: g.wg_reg_done.update(wg, true), ..g };
    assert(cta_state_shapes(post, ctx.n_threads()) && cta_threads_well_formed(post)) by {
        reveal(wg_prologue_inv);
        lemma_wg_pc_advance_wf(pre, post, ctx.n_threads());
    }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g2);
    assert(wg_reg_inv(ctx, plan, post, g2)) by {
        reveal(wg_reg_inv);
        reveal(cta_step_warpgroup);
        reveal(spec_setmaxnreg_pre_ok);
        reveal(spec_wg_regs);
        reveal(spec_wgmma_reg_cap_ok);
        assert((ctx.n_threads() / 128) as nat == lay.n_wgs() && lay.cons_regs as int >= (
        lay.tile_n as int) / 2);
        assert forall|w2: nat| 1 <= w2 < lay.n_wgs() && g2.wg_reg_done[w2 as int] implies (
        #[trigger] post.wg_reg_cap[w2]) == lay.cons_regs as nat && spec_wgmma_reg_cap_ok(
            &ctx.l,
            ctx.lines(),
            post.wg_reg_cap,
            w2,
            lay.tile_n as int,
        ) by {
            if w2 != wg as nat {
                assert(post.wg_reg_cap[w2] == pre.wg_reg_cap[w2]);
            }
        }
    }
    lemma_cons_frame_slots_untouched(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g2);
    assert(wg_cons_inv(ctx, plan, post, g2)) by {
        assert forall|ct: int|
            #![trigger post.threads[128 + ct]]
            0 <= ct < lay.cons_threads() implies wg_cons_thread_ok(ctx, plan, post, g2, ct) by {
            reveal(wg_cons_inv);
            let _ = pre.threads[128 + ct];
            assert((1 + ct / 128 == wg) <==> (leader <= 128 + ct < leader + 128));
            if leader <= 128 + ct < leader + 128 {
                reveal(WgSymFile::matches_thread);
                reveal(expected_branch_hist);
                assert(g2.wg_reg_done[wg] && post.threads[128 + ct].pc == pcs.cons_inc_pc + 1);
            } else {
                assert(g2.wg_reg_done[1 + ct / 128] == g.wg_reg_done[1 + ct / 128]);
            }
        }
        assert forall|cwg: int|
            #![trigger g2.wgmma_k[cwg]]
            0 <= cwg < lay.cons_wgs as int implies wg_cons_wg_ok(ctx, plan, post, g2, cwg) by {
            lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg);
        }
        assert(forall|pi: int|
            0 <= pi < post.pending_wgmmas.len() ==> 1 <= (
            #[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs()) by {
            reveal(wg_cons_inv);
        }
        lemma_wg_cons_inv_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    g2
}

} // verus!
