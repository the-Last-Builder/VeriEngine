//! Matrix store lane histories, readiness and register arguments.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_epi_intro::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_geom::*;
use super::epi_stmatrix_cells::*;
use super::epi_stmatrix_exists::*;
use super::epi_stmatrix_step::*;
pub use super::matrix_layout::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_inv::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::matrix::SharedRange;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_epi_history(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, ct: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        0 <= ct < plan.layout.cons_threads(),
        pre.threads[128 + ct].pc > plan.pcs.cons_exit_label_pc,
    ensures
        pre.warp_branch_history[128 + ct] == wg_branch_hist_for(
            ctx.lines(),
            plan,
            128,
            pre.threads[128 + ct].pc,
            plan.layout.trips(),
            CollectiveScope::Warp,
        ),
{
    reveal(wg_cta_inv);
    reveal(wg_cons_inv);
    assert(g.cons_iter[ct] == plan.layout.trips());
}

#[verifier::rlimit(80)]
pub proof fn lemma_chunk_ready(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    cw: int,
    ch: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        0 <= cw < 4 * (plan.layout.cons_wgs as int),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } && 0 <= ch
            < stmatrix_sites@.len() && forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[128 + 32 * cw + lane]).pc
                == stmatrix_sites@[ch].pc as nat,
    ensures
        g.epi.warps_done[cw] == ch as nat,
        !g.epi.s2g_issued,
        !g.epi.s2g_committed,
        !g.epi.s2g_retired,
        pre.pending_stores.len() == 0,
        !g.epi.epi_arrived[32 * cw],
        pre.threads[128].pc <= plan.epilogue->TmaStoreS2g_wait_bra_pc,
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, range) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let cwg = cw / 4;
    let warp = cw % 4;
    let leader = 128 + 32 * cw;
    let ep = plan.epilogue;
    let stmatrix_sites = ep->TmaStoreS2g_stmatrix_sites@;
    let wait_pc = ep->TmaStoreS2g_wait_pc;
    let wait_bra_pc = ep->TmaStoreS2g_wait_bra_pc;
    let s2g_pc = ep->TmaStoreS2g_s2g_pc;
    let sm = stmatrix_sites[ch];
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
    super::dispatch::lemma_consumer_pc(ctx, plan, pre, g, 128);
    assert(g.epi.warps_done[cw] == ch as nat && !g.epi.s2g_issued && pre.pending_stores.len() == 0
        && !g.epi.epi_arrived[32 * cw] && pre.threads[128].pc <= wait_bra_pc) by {
        reveal(wg_epi_inv);
        reveal(wg_cons_inv);
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
        assert(pre.threads[128].pc <= plan.pcs.ret_pc);
        let wd = g.epi.warps_done[cw];
        assert(pre.threads[leader + 0].pc == sm.pc as nat);
        if ch > 0 {
            assert(pre.threads[128 + 32 * cw + 0].pc > stmatrix_sites[ch - 1].pc);
            assert(ch - 1 < wd);
        }
        assert(ch >= wd);
        assert(!g.epi.epi_arrived[32 * cw]);
        super::cons_frame_inv::lemma_wg_count_false_one(g.epi.epi_arrived, 32 * cw);
        assert(wg_count_false(g.epi.epi_arrived) > 0);
        assert(!wg_passed_wait(
            ctx.lines(),
            wait_pc,
            wait_bra_pc,
            plan.pcs.ret_pc,
            pre.threads[128],
        ));
        assert(pre.threads[128].pc <= wait_bra_pc && pre.threads[128].pc < s2g_pc);
    }
}

#[verifier::rlimit(80)]
proof fn lemma_lane(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    cw: int,
    ch: int,
    lane: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        0 <= cw < 4 * (plan.layout.cons_wgs as int),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } && 0 <= ch
            < stmatrix_sites@.len() && forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[128 + 32 * cw + lane]).pc
                == stmatrix_sites@[ch].pc as nat,
        0 <= lane < 32,
    ensures
        ({
            let lay = plan.layout;
            let sm = plan.epilogue->TmaStoreS2g_stmatrix_sites@[ch];
            let leader = 128 + 32 * cw;
            let gm = WgEpiGeom {
                epi_base: region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0
                    + wg_plan_epi_off(plan) as int,
                cons_wgs: lay.cons_wgs as int,
                tile_n: lay.tile_n as int,
                sw: plan.epilogue->TmaStoreS2g_epi_swizzle,
            };
            {
                let th = pre.threads[leader + lane];
                &&& th.pc == sm.pc && pre.warp_branch_history[leader + lane]
                    == pre.warp_branch_history[leader]
                &&& wgmma_reg_hazard_free(
                    pre.pending_wgmmas,
                    leader + lane,
                    KernelInst::StMatrixX4B16 { addr_r: sm.addr_r, vals_r4: sm.vals, trans: false },
                )
                &&& spec_current_r(th, sm.addr_r) == Ok(gm.stmatrix_row(cw / 4, cw % 4, ch, lane))
                &&& (forall|i: int|
                    0 <= i < 4 ==> spec_current_r(th, #[trigger] sm.vals[i]) is Ok && (forall|
                        h: int,
                    |
                        0 <= h < 2 ==> #[trigger] pre.packed_regs[leader + lane].dom().contains(
                            (sm.vals[i].id, h),
                        )))
            }
        }),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, range) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let cwg = cw / 4;
    let warp = cw % 4;
    let leader = 128 + 32 * cw;
    let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
    let stmatrix_sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
    let fence_pc = plan.epilogue->TmaStoreS2g_fence_pc;
    let sm = stmatrix_sites[ch];
    let sc = WgStMatStepCtx {
        l: ctx.l,
        svc: ctx.svc,
        c: ctx.c,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
        region_id: lay.arena_region,
        geom: gm,
        cwg,
        warp,
        chunk: ch,
        pc: sm.pc as nat,
    };
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_slots_inv(ctx, plan, pre, g) && wg_cons_inv(
        ctx,
        plan,
        pre,
        g,
    ) && wg_epi_inv(ctx, plan, pre, g)) by {
        reveal(wg_cta_inv);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by {
        reveal(wg_prologue_inv);
    }
    assert(stmatrix_sites.len() == lay.num_acc() / 8 && sm.pc < fence_pc
        && ctx.lines()[sm.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::StMatrixX4B16 { addr_r: sm.addr_r, vals_r4: sm.vals, trans: false },
    }) && (sm.addr_r.id as int) < plan.sym_at@[sm.pc as int].r.len()
        && plan.sym_at@[sm.pc as int].r[sm.addr_r.id as int] == WgSymU32::EpiSwzAddr {
        col_off: (32 * ch) as u32,
        swizzle: epi_swizzle,
    } && (forall|j: int|
        0 <= j < 4 ==> (sm.vals[j].id as int) < plan.sym_at@[sm.pc as int].r.len()
            && plan.sym_at@[sm.pc as int].r[sm.vals[j].id as int] == WgSymU32::PackedBf16 {
            lo_acc: (8 * ch + 2 * j) as u32,
            hi_acc: (8 * ch + 2 * j + 1) as u32,
        })) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
        let _ = stmatrix_sites[ch];
    }

    let wg = (1 + cwg) as nat;
    assert(pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0) by {
        reveal(wg_cons_inv);
        assert(pre.threads[leader + 0].pc == sm.pc as nat && 128 * (1 + cwg) + 32 * warp == leader);
        let _ = g.wgmma_k[cwg];
        if plan.pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (1
            + cwg)].pc <= plan.pcs.cons_wgmma_wait_pc {
            assert(pre.threads[128 * (1 + cwg) + 32 * warp].pc <= plan.pcs.cons_wgmma_wait_pc);
        }
    }
    lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
    assert(pre.threads[leader + 0].pc == sc.pc);
    lemma_epi_history(ctx, plan, pre, g, 32 * cw);
    assert(pre.threads[leader + lane].pc == sc.pc);
    lemma_epi_history(ctx, plan, pre, g, 32 * cw + lane);
    let t = leader + lane;
    let ct = 32 * cw + lane;
    assert(128 + ct == t && (t / 128) as nat == wg && pre.threads[leader + 0].pc == sc.pc);
    lemma_wg_plan_env_valid(ctx, plan, t, lay.trips());
    lemma_epi_swz_addr_eq(gm, cwg, warp, ch, lane);
    reveal(wg_cons_inv);
    reveal(wg_epi_inv);
    reveal(WgSymFile::matches_thread);
    assert(pre.warp_branch_history[leader + lane] == pre.warp_branch_history[leader]);
    assert(pre.threads[128 + ct].pc == sm.pc && g.cons_iter[ct] == lay.trips());
    assert(pre.threads[128 + 32 * cw].pc == sm.pc && g.cons_iter[32 * cw] == lay.trips());
    assert(plan.sym_at@[sm.pc as int].matches_thread(
        wg_eval_env(ctx, plan, t, lay.trips()),
        pre.threads[t],
    ));
    let env = wg_eval_env(ctx, plan, t, lay.trips());
    assert(env.cons_wg() == cwg && env.wg_warp() == warp && env.lane() == lane && env.epi_lin(
        (32 * ch) as u32,
    ) == (64 * cwg + 16 * warp + (lane % 16)) * gm.row_bytes() + 16 * (lane / 16) + 32 * ch);
    assert(plan.sym_at@[sm.pc as int].r[sm.addr_r.id as int].eval(env) == Some(
        sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, lane),
    ));
    assert(spec_current_r(pre.threads[t], sm.addr_r) == Ok(
        sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, lane),
    ));
    assert forall|i: int| 0 <= i < 4 implies spec_current_r(
        pre.threads[t],
        #[trigger] sm.vals[i],
    ) is Ok && (forall|h: int|
        0 <= h < 2 ==> #[trigger] pre.packed_regs[t].dom().contains((sm.vals[i].id, h))) by {
        let rid = sm.vals[i].id as int;
        let _ = plan.sym_at@[pre.threads[128 + ct].pc as int].r[rid];
    }
}

#[verifier::rlimit(80)]
pub proof fn lemma_cons_epi_stmatrix_pre(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    cw: int,
    ch: int,
) -> (sc: WgStMatStepCtx)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        0 <= cw < 4 * (plan.layout.cons_wgs as int),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } && 0 <= ch
            < stmatrix_sites@.len() && forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[128 + 32 * cw + lane]).pc
                == stmatrix_sites@[ch].pc as nat,
    ensures
        ({
            let (gm, _) = (
                WgEpiGeom {
                    epi_base: region_base_addr(
                        &ctx.l,
                        ctx.place(),
                        plan.layout.arena_region,
                    )->Some_0 + (wg_plan_epi_off(plan) as int),
                    cons_wgs: plan.layout.cons_wgs as int,
                    tile_n: plan.layout.tile_n as int,
                    sw: match plan.epilogue {
                        WgEpiloguePlan::TmaStoreS2g { epi_swizzle, .. } => epi_swizzle,
                        _ => verikernel_model::launch::SwizzleKind::Linear,
                    },
                },
                0int,
            );
            match plan.epilogue {
                WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } => {
                    let sm = stmatrix_sites@[ch];
                    &&& sc == WgStMatStepCtx {
                        l: ctx.l,
                        svc: ctx.svc,
                        c: ctx.c,
                        place: ctx.place(),
                        lines: ctx.lines(),
                        members: ctx.members,
                        region_id: plan.layout.arena_region,
                        geom: gm,
                        cwg: cw / 4,
                        warp: cw % 4,
                        chunk: ch,
                        pc: sm.pc as nat,
                    }
                    &&& g.epi.warps_done[cw] == ch as nat
                    &&& stmatrix_step_pre(sc, pre, sm.addr_r, sm.vals)
                },
                _ => false,
            }
        }),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, range) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let cwg = cw / 4;
    let warp = cw % 4;
    let leader = 128 + 32 * cw;
    let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
    let stmatrix_sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
    let fence_pc = plan.epilogue->TmaStoreS2g_fence_pc;
    let sm = stmatrix_sites[ch];
    let sc = WgStMatStepCtx {
        l: ctx.l,
        svc: ctx.svc,
        c: ctx.c,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
        region_id: lay.arena_region,
        geom: gm,
        cwg,
        warp,
        chunk: ch,
        pc: sm.pc as nat,
    };
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_slots_inv(ctx, plan, pre, g) && wg_cons_inv(
        ctx,
        plan,
        pre,
        g,
    ) && wg_epi_inv(ctx, plan, pre, g)) by {
        reveal(wg_cta_inv);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by {
        reveal(wg_prologue_inv);
    }
    assert(stmatrix_sites.len() == lay.num_acc() / 8 && sm.pc < fence_pc
        && ctx.lines()[sm.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::StMatrixX4B16 { addr_r: sm.addr_r, vals_r4: sm.vals, trans: false },
    }) && (sm.addr_r.id as int) < plan.sym_at@[sm.pc as int].r.len()
        && plan.sym_at@[sm.pc as int].r[sm.addr_r.id as int] == WgSymU32::EpiSwzAddr {
        col_off: (32 * ch) as u32,
        swizzle: epi_swizzle,
    } && (forall|j: int|
        0 <= j < 4 ==> (sm.vals[j].id as int) < plan.sym_at@[sm.pc as int].r.len()
            && plan.sym_at@[sm.pc as int].r[sm.vals[j].id as int] == WgSymU32::PackedBf16 {
            lo_acc: (8 * ch + 2 * j) as u32,
            hi_acc: (8 * ch + 2 * j + 1) as u32,
        })) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
        let _ = stmatrix_sites[ch];
    }
    lemma_chunk_ready(ctx, plan, pre, g, cw, ch);
    assert forall|lane: int| 0 <= lane < 32 implies {
        let th = pre.threads[leader + lane];
        &&& th.pc == sc.pc && pre.warp_branch_history[leader + lane]
            == pre.warp_branch_history[leader]
        &&& wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            leader + lane,
            KernelInst::StMatrixX4B16 { addr_r: sm.addr_r, vals_r4: sm.vals, trans: false },
        )
        &&& spec_current_r(th, sm.addr_r) == Ok(
            #[trigger] sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, lane),
        )
        &&& (forall|i: int|
            0 <= i < 4 ==> spec_current_r(th, #[trigger] sm.vals[i]) is Ok && (forall|h: int|
                0 <= h < 2 ==> #[trigger] pre.packed_regs[leader + lane].dom().contains(
                    (sm.vals[i].id, h),
                )))
    } by {
        lemma_lane(ctx, plan, pre, g, cw, ch, lane);
        assert(pre.threads[leader + lane].pc == sc.pc);
    }
    super::matrix_memory::lemma_stmatrix_memory(ctx, plan, pre, g, cw, ch);
    assert(32 * (4 + 4 * sc.cwg + sc.warp) == leader && sc.members.len() == ctx.n_threads());
    assert(sc.pc < sc.lines.len() && 0 <= sc.chunk < gm.tile_n / 16);
    assert(sc.geom == gm && sc.cwg == cwg && sc.warp == warp && sc.chunk == ch);
    assert(sc.geom.epi_base >= range.base && sc.geom.epi_base + sc.geom.epi_bytes() <= range.base
        + range.bytes);
    assert(sc.lines[sc.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::StMatrixX4B16 { addr_r: sm.addr_r, vals_r4: sm.vals, trans: false },
    }));
    assert forall|p: int| 0 <= p < 32 implies {
        let r = #[trigger] sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p);
        let lo = 32 * (4 + 4 * sc.cwg + sc.warp);
        let vc = vclock_join_range(pre.vclock, lo, lo + 32, sc.members.len());
        let acq = tma_acq_join_range(pre.tma_acquired, lo, lo + 32);
        &&& smem_free_of_pending_loads(pre.pending_loads, r, 16)
        &&& smem_free_of_unread_stores(pre.pending_stores, r, 16)
        &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, r, 16)
        &&& (forall|a: int|
            r <= a < r + 16 ==> #[trigger] smem_byte_writable(vc, acq, pre, a, false))
    } by {
        assert(gm.stmatrix_row(cwg, warp, ch, p) == sc.geom.stmatrix_row(
            sc.cwg,
            sc.warp,
            sc.chunk,
            p,
        ));
    }
    assert forall|lane: int| 0 <= lane < 32 implies #[trigger] pre.warp_branch_history[32 * (4 + 4
        * sc.cwg + sc.warp) + lane] == pre.warp_branch_history[leader] by {
        lemma_lane(ctx, plan, pre, g, cw, ch, lane);
    }
    assert(stmatrix_step_pre(sc, pre, sm.addr_r, sm.vals)) by {
        reveal(stmatrix_step_pre);
    }
    sc
}

} // verus!
