//! Initial CTA state establishment (`lemma_wg_init_inv_impl`) for the 6-clause
//! opaque invariant `wg_cta_inv`.
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::producer_frame::reg_arith::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::concurrency::reg_budget::spec_cta_reg_budget;
use crate::tiled::pipeline::cta_wf::lemma_cta_initial_well_formed;
use verikernel_model::satisfaction::general::*;
use verikernel_model::spec_mem_well_formed;
use verimath_model::analysis::Cut;
use vstd::prelude::*;

verus! {

/// Construct the initial ghost witness `g0` for `cta_initial`.
pub open spec fn wg_initial_ghost(plan: WgPlan) -> WgGhost {
    let lay = plan.layout;
    let cth = lay.cons_threads();
    WgGhost {
        bar_done: false,
        wg_reg_done: Seq::new(lay.n_wgs(), |_w: int| false),
        slots: Seq::new(lay.stages as nat, |_s: int| SlotPhase::Empty { epoch: 0nat }),
        prod_iter: Seq::new(128nat, |_t: int| 0nat),
        cons_iter: Seq::new(cth, |_ct: int| 0nat),
        wgmma_k: Seq::new(lay.cons_wgs as nat, |_w: int| 0nat),
        wgmma_committed: Seq::new(lay.cons_wgs as nat, |_w: int| false),
        acc_words: Seq::new(cth, |_ct: int| Seq::new(lay.num_acc(), |_a: int| 0int)),
        epi: EpiGhost {
            warps_done: Seq::new(4 * (lay.cons_wgs as nat), |_w: int| 0nat),
            fenced: Seq::new(cth, |_ct: int| false),
            epi_arrived: Seq::new(cth, |_ct: int| false),
            stores_done: Seq::new(cth, |_ct: int| 0nat),
            store_ev_idx: Seq::new(cth, |_ct: int| Map::<nat, int>::empty()),
            s2g_issued: false,
            s2g_committed: false,
            s2g_read_done: false,
            s2g_retired: false,
        },
    }
}

/// Prove `wg_prologue_inv` and `wg_reg_inv` on `cta_initial`.
proof fn lemma_init_prologue_and_reg(ctx: WgCtx, plan: WgPlan)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        wg_prologue_inv(
            ctx,
            plan,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            wg_initial_ghost(plan),
        ),
        wg_reg_inv(
            ctx,
            plan,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            wg_initial_ghost(plan),
        ),
{
    let n = ctx.n_threads();
    let st = cta_initial(&ctx.p, ctx.mem, n);
    let g = wg_initial_ghost(plan);
    let lay = plan.layout;
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    reveal(wg_pcs_valid);
    reveal(wg_prologue_inv);
    reveal(wg_reg_inv);
    reveal(WgSymFile::matches_thread);
    assert(spec_mem_well_formed(ctx.mem)) by {
        reveal(WgCtx::wf);
        reveal(binding);
    };
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    lemma_cta_initial_well_formed(&ctx.p, ctx.mem, n);
    assert(n == lay.num_threads as nat && n == lay.n_wgs() * 128) by (nonlinear_arith)
        requires
            n == lay.num_threads as nat,
            lay.num_threads == (1 + lay.cons_wgs) * 128,
            lay.n_wgs() == 1 + lay.cons_wgs as nat,
    ;
    assert forall|t: int| 0 <= t < n implies {
        let th = #[trigger] st.threads[t];
        &&& th.pc < ctx.lines().len()
        &&& (t < 128 ==> th.mem == ctx.mem)
        &&& st.bar_epoch[t] == 0nat
        &&& st.block_branch_history[t] == Seq::<(nat, bool)>::empty()
        &&& (t == 0 ==> th.pc <= plan.pcs.bar_sync_pc)
        &&& (t > 0 ==> th.pc <= plan.pcs.init_bra_pc || th.pc == plan.pcs.init_join_pc || th.pc
            == plan.pcs.bar_sync_pc)
        &&& plan.sym_at@[th.pc as int].matches_thread(wg_eval_env(ctx, plan, t, 0), th)
        &&& st.warp_branch_history[t] == Seq::<(nat, bool)>::empty()
        &&& st.wg_branch_history[t] == Seq::<(nat, bool)>::empty()
        &&& st.consumer_cursor[t] == Map::<int, nat>::empty()
        &&& st.tma_acquired[t] == Map::<int, nat>::empty()
    } by {
        assert(st.threads[t].pc == 0);
    };
    assert(st.barrier_phase_vclock =~= Map::<(int, nat), Seq<nat>>::empty());
    assert(st.barrier_phase_tma =~= Map::<(int, nat), Map<int, nat>>::empty());
    assert(st.barriers =~= Map::<int, verikernel_model::satisfaction::grouped::barrier::transaction::phase::Phase>::empty());
    assert(st.smem =~= Map::<int, int>::empty());
    assert(st.smem_ideal =~= Map::<int, (verimath_model::opspec::Storage, Cut)>::empty());
    assert(st.smem_last_write =~= Map::<int, (nat, nat)>::empty());
    assert(st.smem_last_reads =~= Map::<int, Map<nat, nat>>::empty());
    assert(st.smem_tma_sync =~= Map::<int, (int, nat)>::empty());
    assert(st.smem_unpublished_generic =~= Map::<int, nat>::empty());
    assert(st.next_bulk_group =~= Map::<nat, nat>::empty());
    lemma_wg_reg_sum_empty(lay.n_wgs(), lay.base_regs as nat);
    assert(lay.n_wgs() * 128 * (lay.base_regs as nat) <= spec_cta_reg_budget(ctx.l.target_arch))
        by (nonlinear_arith)
        requires
            lay.n_wgs() == 1 + lay.cons_wgs as nat,
            ((1 + (lay.cons_wgs as int)) * 128) * (lay.base_regs as int) <= (spec_cta_reg_budget(
                ctx.l.target_arch,
            ) as int),
    ;
}

/// Prove `wg_slots_inv`, `wg_prod_inv`, `wg_cons_inv`, and `wg_epi_inv` on `cta_initial`.
proof fn lemma_init_ring_cons_epi(ctx: WgCtx, plan: WgPlan)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        wg_slots_inv(
            ctx,
            plan,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            wg_initial_ghost(plan),
        ),
        wg_prod_inv(
            ctx,
            plan,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            wg_initial_ghost(plan),
        ),
        wg_cons_inv(
            ctx,
            plan,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            wg_initial_ghost(plan),
        ),
        wg_epi_inv(
            ctx,
            plan,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            wg_initial_ghost(plan),
        ),
{
    let n = ctx.n_threads();
    let st = cta_initial(&ctx.p, ctx.mem, n);
    let g = wg_initial_ghost(plan);
    let lay = plan.layout;
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    reveal(wg_slots_inv);
    reveal(wg_prod_inv);
    reveal(wg_cons_inv);
    reveal(wg_epi_inv);
    assert(st.global_ideal =~= Map::<int, Cut>::empty());
    assert(st.smem_last_write =~= Map::<int, (nat, nat)>::empty());
    assert(st.smem_unpublished_generic =~= Map::<int, nat>::empty());
    assert(st.wgmma_seen_fence.len() >= 1 && !st.wgmma_seen_fence[0]) by {
        assert(n == (1 + lay.cons_wgs as nat) * 128 && n / 128 == 1 + lay.cons_wgs as nat)
            by (nonlinear_arith)
            requires
                n == lay.num_threads as nat,
                lay.num_threads == (1 + lay.cons_wgs) * 128,
        ;
    };
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => {},
        WgEpiloguePlan::TmaStoreS2g { .. } => {},
    }
}

/// Top-level implementation of `slot_ownership::lemma_wg_init_inv`.
pub proof fn lemma_wg_init_inv_impl(ctx: WgCtx, plan: WgPlan) -> (g0: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        wg_cta_inv(ctx, plan, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g0),
{
    let g0 = wg_initial_ghost(plan);
    lemma_init_prologue_and_reg(ctx, plan);
    lemma_init_ring_cons_epi(ctx, plan);
    reveal(wg_cta_inv);
    g0
}

} // verus!
