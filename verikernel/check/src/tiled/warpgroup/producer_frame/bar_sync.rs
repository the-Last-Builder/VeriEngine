//! CTA-wide prologue `BarSync` transition (`lemma_prologue_bar_sync_step_impl`):
//! flips `g.bar_done: false -> true`, establishes `barrier_visible_to` across all
//! CTA threads and barriers, and initializes post-`BarSync` clauses 3–6.
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::slot_ownership::tma_helpers::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::pcs_facts::*;
use crate::tiled::pipeline::cta_wf::{cta_threads_well_formed, lemma_cta_step_preserves_well_formed};
use crate::tiled::pipeline::ring_layout::slot_laps_done;
use crate::tiled::pipeline::sym_val::region_base_addr;
use verikernel_model::ir::{FlatPtxLine, KernelInst};
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::spec_with_pc;
use vstd::prelude::*;

verus! {

/// Exact post-state of the CTA-wide prologue `BarSync` transition.
pub open spec fn is_barsync_post(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState) -> bool {
    let n = ctx.n_threads();
    let pc = plan.pcs.bar_sync_pc as nat;
    let merged_vc = vclock_join_range(pre.vclock, 0, n as int, n);
    let merged_acq = tma_acq_join_range(pre.tma_acquired, 0, n as int);
    post == (CtaState {
        threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], pc + 1)),
        vclock: Seq::new(n, |t: int| vclock_tick(merged_vc, t)),
        tma_acquired: Seq::new(n, |_t: int| merged_acq),
        bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
        ..pre
    })
}

/// Unpack `cta_step` when every thread sits at `BarSync` (`!g.bar_done`),
/// proving that `post` must be the exact CTA-wide `BarSync` rendezvous state.
proof fn lemma_unpack_prologue_bar_sync(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    pc: nat,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        pc < ctx.lines().len(),
        ctx.lines()[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t]
                == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0],
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
        ),
    ensures
        !g.bar_done,
        pc == plan.pcs.bar_sync_pc as nat,
        is_barsync_post(ctx, plan, pre, post),
{
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_n_threads(ctx, plan);
    let lines = ctx.lines();
    let pcs = plan.pcs;
    assert(pre.threads[0].pc == pc);
    assert(pc <= pcs.prod_done_bra_pc || pc == pcs.done_label_pc || pc == pcs.ret_pc) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(wg_prod_inv);
        let _ = pre.threads[0];
    };
    lemma_wg_prod_pc_scope_facts(&ctx.s, &ctx.p, &ctx.l, plan, pc);
    assert(!g.bar_done && pre.threads.len() == ctx.n_threads() && pre.pending_loads.len() == 0
        && pre.pending_stores.len() == 0) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        let _ = pre.threads[0];
    };
    assert(forall|t: int|
        0 <= t < ctx.n_threads() ==> !cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            lines,
            ctx.members,
            pre,
            post,
            t,
        )) by {
        reveal(cta_step_single_thread);
    };
    assert(forall|g0: int, p0: nat|
        !cta_step_warp(&ctx.l, ctx.svc, ctx.c, ctx.place(), lines, ctx.members, pre, post, g0, p0))
        by {
        reveal(cta_step_warp);
        assert forall|g0: int, p0: nat|
            !cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                lines,
                ctx.members,
                pre,
                post,
                g0,
                p0,
            ) by {
            if 0 <= g0 && 32 * g0 + 32 <= ctx.n_threads() {
                let w_pre = pre.threads.subrange(32 * g0, 32 * g0 + 32);
                assert(w_pre[0] == pre.threads[32 * g0] && pre.threads[32 * g0].pc == pc);
            }
        };
    };
    assert(forall|g0: int, p0: nat|
        !cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), lines, pre, post, g0, p0)) by {
        reveal(cta_step_warpgroup);
        assert forall|g0: int, p0: nat|
            !cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), lines, pre, post, g0, p0) by {
            if 0 <= g0 && 128 * g0 + 128 <= pre.threads.len() {
                let wg_pre = pre.threads.subrange(128 * g0, 128 * g0 + 128);
                assert(wg_pre[0] == pre.threads[128 * g0] && pre.threads[128 * g0].pc == pc);
            }
        };
    };
    assert(forall|idx: int, chunk: u32, reads: Seq<verikernel_model::operational::MemoryEvent>|
        !cta_step_tma_service(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, chunk, reads))
        by {
        reveal(cta_step_tma_service);
    };
    assert(forall|idx: int, sb: Seq<Seq<int>>, si: Seq<verimath_model::analysis::Cut>|
        !cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si)) by {
        reveal(cta_step_tma_store_read);
    };
    assert(forall|idx: int, written: Seq<verikernel_model::operational::MemoryEvent>|
        !cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, written)) by {
        reveal(cta_step_tma_retire);
    };
    reveal(cta_step);
    let pc_step = choose|p0: nat|
        p0 < lines.len() && (#[trigger] lines[p0 as int]) == (FlatPtxLine::Inst {
            inst: KernelInst::BarSync,
        }) && (forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == p0);
    assert(pc_step == pc) by {
        let _ = pre.threads[0];
    };
}

/// Establish `wg_prologue_inv` right after prologue `BarSync`.
proof fn lemma_barsync_prologue(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        !g.bar_done,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == plan.pcs.bar_sync_pc
                as nat,
        is_barsync_post(ctx, plan, pre, post),
        cta_threads_well_formed(post),
    ensures
        wg_prologue_inv(ctx, plan, post, WgGhost { bar_done: true, ..g }),
{
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_epi_pc_facts(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let n = ctx.n_threads();
    let stgs = lay.stages as nat;
    let merged_vc = vclock_join_range(pre.vclock, 0, n as int, n);
    assert(pre.threads[0].pc == pcs.bar_sync_pc && pre.threads[0].pc > pcs.init_fence_pc);
    assert(cta_state_shapes(post, n)) by {
        assert forall|t: int| 0 <= t < n implies (#[trigger] post.vclock[t]).len() == n by {
            lemma_vclock_join_range_ge_elem(pre.vclock, n, 0, 0);
        };
    };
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
    assert forall|si: nat| si < stgs implies {
        let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
        let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
        &&& post.barriers.dom().contains(fm) && post.barriers.dom().contains(em)
        &&& post.barrier_init_owner.get(fm) == Some(0nat)
        &&& post.barrier_init_owner.get(em) == Some(0nat)
        &&& post.barrier_released.get(fm) == Some(true)
        &&& post.barrier_released.get(em) == Some(true)
        &&& post.barrier_release_clock.dom().contains(fm)
        &&& post.barrier_release_clock[fm] <= pre.vclock[0][0]
        &&& post.barrier_release_clock.dom().contains(em)
        &&& post.barrier_release_clock[em] <= pre.vclock[0][0]
    } by {
        lemma_wg_init_site_at(&ctx.s, &ctx.p, &ctx.l, plan, 2 * (si as int));
        lemma_wg_init_site_at(&ctx.s, &ctx.p, &ctx.l, plan, 2 * (si as int) + 1);
        let _ = pcs.init_sites@[2 * (si as int)];
        let _ = pcs.init_sites@[2 * (si as int) + 1];
    };
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => {},
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, .. } => {
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            assert(post.barriers.dom().contains(eb) && post.barrier_init_owner.get(eb) == Some(0nat)
                && post.barrier_released.get(eb) == Some(true)
                && post.barrier_release_clock.dom().contains(eb)
                && post.barrier_release_clock[eb] <= pre.vclock[0][0]);
        },
    }
    assert forall|addr: int| #[trigger] post.barriers.dom().contains(addr) <==> (
        (exists|si: nat|
            #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), si)]
            #![trigger lay.empty_bar_addr(&ctx.l, ctx.place(), si)]
            si < stgs && (addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
                || addr == lay.empty_bar_addr(&ctx.l, ctx.place(), si)))
        || match plan.epilogue {
            WgEpiloguePlan::TmaStoreS2g { epi_bar_region, .. } =>
                addr == region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0,
            WgEpiloguePlan::GlobalStore { .. } => false,
        }) by {
        if exists|si: nat|
            #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), si)]
            #![trigger lay.empty_bar_addr(&ctx.l, ctx.place(), si)]
            si < stgs && (addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
                || addr == lay.empty_bar_addr(&ctx.l, ctx.place(), si))
        {
            let si = choose|si: nat|
                si < stgs && (addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
                    || addr == lay.empty_bar_addr(&ctx.l, ctx.place(), si));
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        }
    };
    assert forall|t: int, addr: int| 0 <= t < n && post.barriers.dom().contains(addr) implies
        #[trigger] barrier_visible_to(post, t, addr) by {
        lemma_vclock_join_range_ge_elem(pre.vclock, n, 0, 0);
        assert(post.vclock[t][0] >= merged_vc[0] && merged_vc[0] >= pre.vclock[0][0]);
        if exists|si: nat|
            #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), si)]
            #![trigger lay.empty_bar_addr(&ctx.l, ctx.place(), si)]
            si < stgs && (addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
                || addr == lay.empty_bar_addr(&ctx.l, ctx.place(), si))
        {
            let si = choose|si: nat|
                si < stgs && (addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
                    || addr == lay.empty_bar_addr(&ctx.l, ctx.place(), si));
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        }
    };
}

/// Establish `wg_slots_inv` right after prologue `BarSync`.
proof fn lemma_barsync_slots(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        !g.bar_done,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == plan.pcs.bar_sync_pc
                as nat,
        is_barsync_post(ctx, plan, pre, post),
    ensures
        wg_slots_inv(ctx, plan, post, WgGhost { bar_done: true, ..g }),
{
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    reveal(wg_slots_inv);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let g2 = WgGhost { bar_done: true, ..g };
    assert(pre.threads[0].pc == pcs.bar_sync_pc && pre.threads[0].pc > pcs.init_fence_pc);
    assert(wg_prod_issued_k(pcs, g2, post, 0) == 0nat) by {
        reveal(wg_prod_inv);
    };
    assert forall|ct: int| 0 <= ct < lay.cons_threads() implies wg_cons_done_k(pcs, g2, post, ct)
        == 0nat by {
        reveal(wg_cons_inv);
    };
    assert forall|si: nat| si < stgs implies {
        let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
        let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
        post.barriers.get(fm) == Some(phase::start(fm, 1nat)) && post.barriers.get(em)
            == Some(phase::start(em, lay.cons_threads())) && slot_laps_done(0nat, stgs, si) == 0nat
    } by {
        lemma_wg_init_site_at(&ctx.s, &ctx.p, &ctx.l, plan, 2 * (si as int));
        lemma_wg_init_site_at(&ctx.s, &ctx.p, &ctx.l, plan, 2 * (si as int) + 1);
        let _ = pcs.init_sites@[2 * (si as int)];
        let _ = pcs.init_sites@[2 * (si as int) + 1];
    };
}

/// Establish `wg_reg_inv` and `wg_prod_inv` right after `BarSync`.
proof fn lemma_barsync_reg_prod(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        !g.bar_done,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == plan.pcs.bar_sync_pc
                as nat,
        is_barsync_post(ctx, plan, pre, post),
    ensures
        wg_reg_inv(ctx, plan, post, WgGhost { bar_done: true, ..g }),
        wg_prod_inv(ctx, plan, post, WgGhost { bar_done: true, ..g }),
{
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_cta_inv);
    let g2 = WgGhost { bar_done: true, ..g };
    assert(wg_reg_inv(ctx, plan, post, g2)) by {
        reveal(wg_reg_inv);
    };
    assert(wg_prod_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        reveal(wg_reg_inv);
        reveal(wg_prod_inv);
        reveal(super::super::sym::WgSymFile::matches_thread);
        assert forall|t: int| 0 <= t < 128 implies {
            let th = #[trigger] post.threads[t];
            plan.sym_at@[th.pc as int].matches_thread(wg_eval_env(ctx, plan, t, 0), th)
        } by {
            let _ = pre.threads[t];
        };
    };
}

/// Establish `wg_cons_inv` and `wg_epi_inv` right after `BarSync`.
proof fn lemma_barsync_cons_epi(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        !g.bar_done,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == plan.pcs.bar_sync_pc
                as nat,
        is_barsync_post(ctx, plan, pre, post),
    ensures
        wg_cons_inv(ctx, plan, post, WgGhost { bar_done: true, ..g }),
        wg_epi_inv(ctx, plan, post, WgGhost { bar_done: true, ..g }),
{
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_epi_pc_facts(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_cta_inv);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let cth = lay.cons_threads();
    let g2 = WgGhost { bar_done: true, ..g };
    assert(wg_cons_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        reveal(wg_reg_inv);
        reveal(wg_cons_inv);
        reveal(super::super::sym::WgSymFile::matches_thread);
        assert forall|ct: int| 0 <= ct < cth implies {
            let th = #[trigger] post.threads[128 + ct];
            plan.sym_at@[th.pc as int].matches_thread(wg_eval_env(ctx, plan, 128 + ct, 0), th)
        } by {
            let _ = pre.threads[128 + ct];
        };
        assert forall|cwg: int| 0 <= cwg < lay.cons_wgs as int implies {
            let _ = #[trigger] g2.wgmma_k[cwg];
            post.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == (1 + cwg) as nat).len()
                == 0
        } by {
            assert(post.pending_wgmmas.filter(
                |pw: PendingWgmma| pw.warpgroup == (1 + cwg) as nat,
            ) =~= Seq::<PendingWgmma>::empty());
        };
    };
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        reveal(wg_epi_inv);
        assert(post.global_ideal =~= Map::<int, verimath_model::analysis::Cut>::empty());
        assert(post.smem_last_write =~= Map::<int, (nat, nat)>::empty());
        assert(post.smem_unpublished_generic =~= Map::<int, nat>::empty());
        assert forall|ct: int| 0 <= ct < cth implies {
            let th = #[trigger] post.threads[128 + ct];
            th.pc == pcs.bar_sync_pc + 1 && post.consumer_cursor[128 + ct] == Map::<int, nat>::empty()
        } by {
            let _ = pre.threads[128 + ct];
        };
        match plan.epilogue {
            WgEpiloguePlan::GlobalStore { stores } => {
                assert forall|ct: int, k: int|
                    0 <= ct < cth && 0 <= k < stores@.len() implies !((
                #[trigger] post.threads[128 + ct]).pc > (#[trigger] stores@[k]).pc) by {
                    let _ = g.epi.stores_done[ct];
                    let _ = post.threads[128 + ct];
                    let _ = stores@[k];
                };
            },
            WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_bar_init_pc, stmatrix_sites, .. } => {
                let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                assert(pre.threads[0].pc == pcs.bar_sync_pc && pre.threads[0].pc > epi_bar_init_pc);
                assert(g.epi.epi_arrived =~= Seq::new(cth, |_i: int| false));
                lemma_wg_count_false_all_false(cth);
                assert(post.barriers.get(eb) == Some(phase::start(eb, cth)));
                assert(post.barriers[eb] == phase::start(eb, cth));
                assert forall|cw: int, lane: int, ch: int|
                    0 <= cw < 4 * (lay.cons_wgs as int) && 0 <= lane < 32
                        && 0 <= ch < stmatrix_sites@.len() implies !((
                #[trigger] post.threads[128 + 32 * cw + lane]).pc > (
                #[trigger] stmatrix_sites@[ch]).pc) by {
                    let _ = pre.threads[128 + 32 * cw + lane];
                    let _ = stmatrix_sites@[ch];
                };
                assert forall|ct: int| 0 <= ct < cth implies !wg_passed_wait(
                    ctx.lines(),
                    plan.epilogue->TmaStoreS2g_wait_pc,
                    plan.epilogue->TmaStoreS2g_wait_bra_pc,
                    pcs.ret_pc,
                    #[trigger] post.threads[128 + ct],
                ) by {
                    let _ = post.threads[128 + ct];
                    let _ = pre.threads[128 + ct];
                };
                assert(post.threads[128] == post.threads[128 + 0int]);
                let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0
                    + (plan.epilogue->TmaStoreS2g_epi_off as int);
                let esw = plan.epilogue->TmaStoreS2g_epi_swizzle;
                assert forall|r_loc: int, c_loc: int|
                    0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) implies {
                    let _ = #[trigger] tma_swizzle_addr(
                        eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2,
                        esw,
                    );
                    !((c_loc / 16) < g2.epi.warps_done[r_loc / 16])
                } by {
                    assert(0 <= r_loc / 16 < 4 * (lay.cons_wgs as int)) by (nonlinear_arith)
                        requires
                            0 <= r_loc < 64 * (lay.cons_wgs as int),
                    ;
                };
                reveal(spec_thread_bulk_group);
            },
        }
    };
}

/// Top-level implementation of `producer_frame::lemma_prologue_bar_sync_step`.
pub proof fn lemma_prologue_bar_sync_step_impl(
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
        pc < ctx.lines().len(),
        ctx.lines()[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t]
                == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0],
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
        g2.bar_done,
{
    lemma_unpack_prologue_bar_sync(ctx, plan, pre, post, g, pc);
    assert(cta_threads_well_formed(post)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        lemma_cta_step_preserves_well_formed(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
        );
    };
    let g2 = WgGhost { bar_done: true, ..g };
    lemma_barsync_prologue(ctx, plan, pre, post, g);
    lemma_barsync_slots(ctx, plan, pre, post, g);
    lemma_barsync_reg_prod(ctx, plan, pre, post, g);
    lemma_barsync_cons_epi(ctx, plan, pre, post, g);
    reveal(wg_cta_inv);
    g2
}

} // verus!
