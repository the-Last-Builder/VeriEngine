//! Producer WG 0 `SetMaxNReg { regs: prod_regs, is_inc: false }` warpgroup step
//! preservation (`lemma_producer_wg_step_impl`) and step existence
//! (`lemma_producer_wg_step_exists`).
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::slot_ownership::frame_helpers::*;
use super::super::slot_ownership::tma_helpers::*;
use super::super::{WgCtx, WgPlan};
use super::pcs_facts::*;
use super::reg_arith::*;
use crate::tiled::pipeline::cta_wf::cta_threads_well_formed;
use verikernel_model::ir::{FlatPtxLine, KernelInst};
use verikernel_model::satisfaction::general::*;
use verikernel_model::spec_with_pc;
use vstd::prelude::*;

verus! {

/// Any `Warpgroup`-scope line reachable by thread `0` under `wg_cta_inv` must be
/// `plan.pcs.prod_dec_pc` (with `g.bar_done && !g.wg_reg_done[0]`).
pub proof fn lemma_prod_wg_pc_is_dec(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, pc: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        pc < ctx.lines().len(),
        st.threads[0].pc == pc,
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
    ensures
        g.bar_done,
        !g.wg_reg_done[0],
        pc == plan.pcs.prod_dec_pc as nat,
        ctx.lines()[pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SetMaxNReg { regs: plan.layout.prod_regs, is_inc: false },
        }),
{
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    assert(ctx.n_threads() == plan.layout.num_threads as nat && ctx.n_threads() >= 128) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
        lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    };
    let pcs = plan.pcs;
    assert(pc <= pcs.prod_done_bra_pc || pc == pcs.done_label_pc || pc == pcs.ret_pc) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(wg_prod_inv);
        let _ = st.threads[0];
    };
    lemma_wg_prod_pc_scope_facts(&ctx.s, &ctx.p, &ctx.l, plan, pc);
    assert(g.bar_done && !g.wg_reg_done[0]) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(wg_prod_inv);
        let _ = st.threads[0];
    };
}

/// Top-level implementation of `producer_frame::lemma_producer_wg_step`.
pub proof fn lemma_producer_wg_step_impl(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    pc: nat,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, 0, pc),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_n_threads(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let n = ctx.n_threads();
    assert(pc < ctx.lines().len() && pre.threads[0].pc == pc && line_in_scope(
        ctx.lines()[pc as int],
        CollectiveScope::Warpgroup,
    )) by {
        reveal(cta_step_warpgroup);
        let wg_pre = pre.threads.subrange(0, 128);
        assert(wg_pre[0] == pre.threads[0]);
    };
    lemma_prod_wg_pc_is_dec(ctx, plan, pre, g, pc);
    assert(post == (CtaState {
        threads: Seq::new(
            n,
            |t: int|
                if 0 <= t < 128 {
                    spec_with_pc(pre.threads[t], pc + 1)
                } else {
                    pre.threads[t]
                },
        ),
        wg_reg_cap: pre.wg_reg_cap.insert(0nat, lay.prod_regs as nat),
        ..pre
    })) by {
        reveal(cta_step_warpgroup);
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    };
    reveal(wg_cta_inv);
    assert(g.wg_reg_done.len() == lay.n_wgs()) by {
        reveal(wg_reg_inv);
    };
    let g2 = WgGhost { wg_reg_done: g.wg_reg_done.update(0, true), ..g };
    lemma_prod_dec_setmaxnreg_pre_ok(ctx, plan, pre, g);
    assert(wg_prologue_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        lemma_wg_barrier_vis_frame(pre, post, n);
        assert forall|t: int| 0 <= t < n implies {
            let th = #[trigger] post.threads[t];
            &&& th.pc < ctx.lines().len()
            &&& th.pc > pcs.bar_sync_pc
            &&& (t < 128 ==> th.mem == ctx.mem)
            &&& post.bar_epoch[t] == 1nat
            &&& post.block_branch_history[t] == Seq::<(nat, bool)>::empty()
        } by {
            let _ = pre.threads[t];
        };
        assert forall|t: int|
            0 <= t < post.threads.len() implies #[trigger] verikernel_model::spec_state_well_formed(
            post.threads[t],
        ) by {
            assert(verikernel_model::spec_state_well_formed(pre.threads[t]));
        };
    };
    assert(wg_reg_inv(ctx, plan, post, g2)) by {
        reveal(wg_reg_inv);
    };
    assert(wg_slots_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        reveal(wg_slots_inv);
        assert(pre.threads[0].pc == pcs.prod_dec_pc && post.threads[0].pc == pcs.prod_dec_pc + 1);
        assert(wg_prod_issued_k(pcs, g2, post, 0) == wg_prod_issued_k(pcs, g, pre, 0));
        assert forall|ct: int| 0 <= ct < lay.cons_threads() implies wg_cons_done_k(
            pcs,
            g2,
            post,
            ct,
        ) == wg_cons_done_k(pcs, g, pre, ct) && post.vclock[128 + ct][128 + ct] >= pre.vclock[128
            + ct][128 + ct] by {
            assert(post.threads[128 + ct] == pre.threads[128 + ct]);
        };
        assert forall|si: int| 0 <= si < lay.stages as int implies match #[trigger] g2.slots[si] {
            SlotPhase::Filling { tx_funded: false, .. } => false,
            _ => true,
        } by {
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si as nat);
        };
        lemma_wg_slots_frame_unchanged(ctx, plan, pre, post, g, g2);
    };
    assert(wg_prod_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        reveal(wg_prod_inv);
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] pre.threads[t]).pc == pc by {
            reveal(cta_step_warpgroup);
            assert(pre.threads.subrange(0, 128)[t] == pre.threads[t]);
        };
        assert forall|t: int| 0 <= t < 128 implies {
            let th = #[trigger] post.threads[t];
            &&& th.pc == pcs.prod_dec_pc + 1 && g.prod_iter[t] == 0
            &&& pre.threads[t].pc == pcs.prod_dec_pc
            &&& plan.sym_at@[th.pc as int].matches_thread(wg_eval_env(ctx, plan, t, 0), th)
        } by {
            assert(pre.threads[t].pc == pcs.prod_dec_pc);
            assert(plan.sym_at@[pc as int].matches_thread(
                wg_eval_env(ctx, plan, t, 0),
                pre.threads[t],
            ));
            reveal(super::super::sym::WgSymFile::matches_thread);
        };
    };
    assert(wg_cons_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
        assert forall|ct: int| 0 <= ct < lay.cons_threads() implies #[trigger] post.threads[128
            + ct] == pre.threads[128 + ct] by {};
        lemma_wg_cons_frame_unchanged(ctx, plan, pre, post, g, g2);
    };
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        reveal(wg_epi_inv);
        assert forall|ct: int| 0 <= ct < lay.cons_threads() implies #[trigger] post.threads[128
            + ct] == pre.threads[128 + ct] by {};
        lemma_wg_epi_frame_unchanged(ctx, plan, pre, post, g, g2);
    };
    g2
}

/// Step existence for Producer WG 0 at `SetMaxNReg(dec)` (for `lemma_producer_or_prologue_safe`).
pub proof fn lemma_producer_wg_step_exists(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    pc: nat,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        pc < ctx.lines().len(),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
        forall|t: int| 0 <= t < 128 ==> (#[trigger] st.threads[t]).pc == pc,
    ensures
        exists|next: CtaState| #[trigger]
            cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), st, next, 0, pc),
{
    assert(ctx.n_threads() == plan.layout.num_threads as nat && ctx.n_threads() >= 128) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
        lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    };
    assert(st.threads[0].pc == pc);
    lemma_prod_wg_pc_is_dec(ctx, plan, st, g, pc);
    reveal(wg_cta_inv);
    lemma_prod_dec_setmaxnreg_pre_ok(ctx, plan, st, g);
    reveal(wg_prologue_inv);
    reveal(wg_prod_inv);
    reveal(cta_step_warpgroup);
    let n = ctx.n_threads();
    let lay = plan.layout;
    let next = CtaState {
        threads: Seq::new(
            n,
            |t: int|
                if 0 <= t < 128 {
                    spec_with_pc(st.threads[t], pc + 1)
                } else {
                    st.threads[t]
                },
        ),
        wg_reg_cap: st.wg_reg_cap.insert(0nat, lay.prod_regs as nat),
        ..st
    };
    let adv = Seq::new(
        n,
        |t: int|
            if 128 * 0 <= t < 128 * 0 + 128 {
                spec_with_pc(st.threads[t], pc + 1)
            } else {
                st.threads[t]
            },
    );
    assert(next.threads =~= adv);
    assert(next == (CtaState {
        threads: adv,
        wg_reg_cap: st.wg_reg_cap.insert(0nat, lay.prod_regs as nat),
        ..st
    }));
    assert forall|t: int| 0 <= t < 128 implies (#[trigger] st.threads.subrange(0, 128)[t]).pc == pc
        && st.wg_branch_history[t] == st.wg_branch_history[0] by {
        let _ = st.threads[t];
        let _ = st.threads[0];
    };
    assert(cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), st, next, 0, pc));
}

} // verus!
