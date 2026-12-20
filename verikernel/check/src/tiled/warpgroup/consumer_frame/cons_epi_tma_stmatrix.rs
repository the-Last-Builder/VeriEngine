//! Consumer `TmaStoreS2g` epilogue `StMatrixX4B16` warp-collective step preservation &
//! existence (`w = 4 + cw`, `<= 6` args/fn, plus shared `lemma_wg_epi_geom_valid`).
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
use super::cons_wgmma_sync::{lemma_cons_wg_pc_order, lemma_wg_pc_advance_wf};
use super::epi_geom::*;
use super::epi_stmatrix_cells::*;
use super::epi_stmatrix_exists::*;
use super::epi_stmatrix_step::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_inv::expected_branch_hist;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::region_base_addr;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::fragments::bf16_half;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::matrix::SharedRange;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Shared geometry validity and arena/barrier/ring-slot disjointness for `TmaStoreS2g` epilogue.
pub proof fn lemma_wg_epi_geom_valid(ctx: WgCtx, plan: WgPlan) -> (res: (WgEpiGeom, SharedRange))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        plan.epilogue is TmaStoreS2g,
    ensures ({
        let (gm, range) = res;
        let lay = plan.layout;
        match plan.epilogue {
            WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, epi_swizzle, .. } => {
                let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
                &&& gm == WgEpiGeom { epi_base: eaddr, cons_wgs: lay.cons_wgs as int, tile_n: lay.tile_n as int, sw: epi_swizzle }
                &&& gm.valid() && gm.epi_bytes() == epi_bytes as int
                &&& placement::general_binding(&ctx.l, ctx.place(), lay.arena_region) == Some(range)
                &&& placement::general_binding(&ctx.l, ctx.place(), epi_bar_region) is Some
                &&& range.base <= eaddr && eaddr + (epi_bytes as int) <= range.base + range.bytes && range.base + range.bytes <= 4294967296
                &&& eb % 8 == 0 && !spans_overlap(eb, 8, eaddr, epi_bytes as nat)
                &&& (forall|si: nat| si < lay.stages as nat ==> {
                    let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
                    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
                    &&& fm != eb && em != eb
                    &&& !spans_overlap(fm, 8, eaddr, epi_bytes as nat) && !spans_overlap(em, 8, eaddr, epi_bytes as nat)
                    &&& !spans_overlap(sa, lay.a_bytes as nat, eaddr, epi_bytes as nat)
                    &&& !spans_overlap(sb, lay.b_bytes as nat, eaddr, epi_bytes as nat)
                })
            },
            _ => false,
        }
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    let lay = plan.layout;
    match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, epi_swizzle, .. } => {
            let align = if tma_swizzle_align(epi_swizzle) >= (tma_base_align(epi_swizzle) as nat) {
                tma_swizzle_align(epi_swizzle)
            } else {
                tma_base_align(epi_swizzle) as nat
            };
            assert(wg_shared_region_ok(&ctx.l, lay.arena_region, false, align, (epi_off as nat) + (epi_bytes as nat), 1048576)
                && wg_shared_region_ok(&ctx.l, epi_bar_region, true, 8, 8, 1048576)
                && epi_bar_region != lay.arena_region && epi_bar_region != lay.full_region && epi_bar_region != lay.empty_region
                && (epi_bytes as int) == 2 * (lay.tile_m as int) * (lay.tile_n as int) && epi_bytes > 0
                && epi_off % 128 == 0 && (epi_off as int) % tma_base_align(epi_swizzle) == 0
                && !matches!(epi_swizzle, verikernel_model::launch::SwizzleKind::Pad16B)
                && tma_box_row_bytes_valid(epi_swizzle, 2 * (lay.tile_n as int))
                && (align == 16 || align == 128 || align == 256 || align == 512 || align == 1024)) by {
                reveal(wg_plan_valid); reveal(wg_layout_valid);
                assert(epi_bytes > 0) by (nonlinear_arith)
                    requires (epi_bytes as int) == 2 * (lay.tile_m as int) * (lay.tile_n as int), lay.tile_m >= 64, lay.tile_n >= 32;
            }
            lemma_wg_shared_binding(&ctx.l, ctx.place(), lay.arena_region, align, (epi_off as nat) + (epi_bytes as nat), 1048576);
            lemma_wg_shared_binding(&ctx.l, ctx.place(), epi_bar_region, 8, 8, 1048576);
            lemma_wg_distinct_regions_disjoint(&ctx.l, ctx.place(), epi_bar_region, lay.arena_region);
            lemma_wg_distinct_regions_disjoint(&ctx.l, ctx.place(), epi_bar_region, lay.full_region);
            lemma_wg_distinct_regions_disjoint(&ctx.l, ctx.place(), epi_bar_region, lay.empty_region);
            lemma_wg_distinct_regions_disjoint(&ctx.l, ctx.place(), lay.full_region, lay.arena_region);
            lemma_wg_distinct_regions_disjoint(&ctx.l, ctx.place(), lay.empty_region, lay.arena_region);
            let range = placement::general_binding(&ctx.l, ctx.place(), lay.arena_region)->Some_0;
            let rb = range.base as int;
            let eo = epi_off as int;
            let eaddr = rb + eo;
            let ba = tma_base_align(epi_swizzle);
            assert(rb % ba == 0 && rb % 16 == 0) by {
                lemma_fundamental_div_mod(rb, align as int);
                lemma_fundamental_div_mod(align as int, ba);
                assert(align as int % ba == 0 && align as int % 16 == 0);
                lemma_mod_multiples_basic((rb / align as int) * (align as int / ba), ba);
                lemma_mod_multiples_basic((rb / align as int) * (align as int / 16), 16);
            }
            assert(eaddr % ba == 0 && eaddr % 16 == 0) by {
                lemma_fundamental_div_mod(rb, ba);
                lemma_fundamental_div_mod(eo, ba);
                assert(eaddr == (rb / ba + eo / ba) * ba) by (nonlinear_arith)
                    requires eaddr == rb + eo, rb == ba * (rb / ba), eo == ba * (eo / ba);
                lemma_mod_multiples_basic(rb / ba + eo / ba, ba);
                lemma_fundamental_div_mod(rb, 16);
                lemma_fundamental_div_mod(eo, 16);
                assert(eaddr == (rb / 16 + eo / 16) * 16) by (nonlinear_arith)
                    requires eaddr == rb + eo, rb == 16 * (rb / 16), eo == 16 * (eo / 16);
                lemma_mod_multiples_basic(rb / 16 + eo / 16, 16);
            }
            let gm = WgEpiGeom { epi_base: eaddr, cons_wgs: lay.cons_wgs as int, tile_n: lay.tile_n as int, sw: epi_swizzle };
            assert forall|si: nat| si < lay.stages as nat implies {
                let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
                let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
                &&& fm != region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0
                &&& em != region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0
                &&& !spans_overlap(fm, 8, eaddr, epi_bytes as nat) && !spans_overlap(em, 8, eaddr, epi_bytes as nat)
                &&& !spans_overlap(sa, lay.a_bytes as nat, eaddr, epi_bytes as nat)
                &&& !spans_overlap(sb, lay.b_bytes as nat, eaddr, epi_bytes as nat)
            } by {
                let _ = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            }
            (gm, range)
        },
        _ => (WgEpiGeom { epi_base: 0, cons_wgs: 1, tile_n: 32, sw: verikernel_model::launch::SwizzleKind::Linear },
              SharedRange { base: 0, bytes: 0 }),
    }
}

/// Strictly increasing `stmatrix_sites` PCs (`sites[i].pc < sites[j].pc` for `i < j`).
proof fn lemma_stmatrix_sites_strict(sites: Seq<super::super::WgStMatrixSite>, i: int, j: int)
    requires
        0 <= i < j < sites.len(),
        forall|k: int| 0 < k < sites.len() ==> sites[k - 1].pc < (#[trigger] sites[k]).pc,
    ensures
        sites[i].pc < sites[j].pc,
    decreases j - i,
{
    if i + 1 < j { lemma_stmatrix_sites_strict(sites, i, j - 1); let _ = sites[j]; }
    else { let _ = sites[j]; }
}

/// Establish `stmatrix_step_pre` for consumer warp `w = 4 + cw` at `stmatrix_sites[ch].pc`.
proof fn lemma_cons_epi_stmatrix_pre(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    cw: int,
    ch: int,
) -> (sc: WgStMatStepCtx)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 0 <= cw < 4 * (plan.layout.cons_wgs as int),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. }
            && 0 <= ch < stmatrix_sites@.len()
            && forall|lane: int| 0 <= lane < 32 ==> (#[trigger] pre.threads[128 + 32 * cw + lane]).pc == stmatrix_sites@[ch].pc as nat,
    ensures ({
        let (gm, _) = (WgEpiGeom {
            epi_base: region_base_addr(&ctx.l, ctx.place(), plan.layout.arena_region)->Some_0 + (wg_plan_epi_off(plan) as int),
            cons_wgs: plan.layout.cons_wgs as int, tile_n: plan.layout.tile_n as int,
            sw: match plan.epilogue { WgEpiloguePlan::TmaStoreS2g { epi_swizzle, .. } => epi_swizzle, _ => verikernel_model::launch::SwizzleKind::Linear },
        }, 0int);
        match plan.epilogue {
            WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } => {
                let sm = stmatrix_sites@[ch];
                &&& sc == WgStMatStepCtx {
                    l: ctx.l, svc: ctx.svc, c: ctx.c, place: ctx.place(), lines: ctx.lines(),
                    members: ctx.members, region_id: plan.layout.arena_region, geom: gm,
                    cwg: cw / 4, warp: cw % 4, chunk: ch, pc: sm.pc as nat,
                }
                &&& g.epi.warps_done[cw] == ch as nat
                &&& stmatrix_step_pre(sc, pre, sm.addr_r, sm.vals)
            },
            _ => false,
        }
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, range) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let cwg = cw / 4;
    let warp = cw % 4;
    let leader = 128 + 32 * cw;
    let (epi_bar_region, epi_off, epi_bytes, epi_swizzle, stmatrix_sites, fence_pc, arr_pc, wait_pc, wait_bra_pc, s2g_pc) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, epi_swizzle, stmatrix_sites, fence_pc, arr_pc, wait_pc, wait_bra_pc, s2g_pc, .. } =>
            (epi_bar_region, epi_off, epi_bytes, epi_swizzle, stmatrix_sites@, fence_pc, arr_pc, wait_pc, wait_bra_pc, s2g_pc),
        _ => (0u32, 0u32, 0u32, verikernel_model::launch::SwizzleKind::Linear, Seq::empty(), 0usize, 0usize, 0usize, 0usize, 0usize),
    };
    let sm = stmatrix_sites[ch];
    let sc = WgStMatStepCtx {
        l: ctx.l, svc: ctx.svc, c: ctx.c, place: ctx.place(), lines: ctx.lines(),
        members: ctx.members, region_id: lay.arena_region, geom: gm,
        cwg, warp, chunk: ch, pc: sm.pc as nat,
    };
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_slots_inv(ctx, plan, pre, g)
        && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by { reveal(wg_prologue_inv); }
    assert(stmatrix_sites.len() == lay.num_acc() / 8 && sm.pc < fence_pc
        && ctx.lines()[sm.pc as int] == (FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { addr_r: sm.addr_r, vals_r4: sm.vals, trans: false } })
        && (sm.addr_r.id as int) < plan.sym_at@[sm.pc as int].r.len()
        && plan.sym_at@[sm.pc as int].r[sm.addr_r.id as int] == WgSymU32::EpiSwzAddr { col_off: (32 * ch) as u32, swizzle: epi_swizzle }
        && (forall|j: int| 0 <= j < 4 ==> (sm.vals[j].id as int) < plan.sym_at@[sm.pc as int].r.len()
            && plan.sym_at@[sm.pc as int].r[sm.vals[j].id as int] == WgSymU32::PackedBf16 { lo_acc: (8 * ch + 2 * j) as u32, hi_acc: (8 * ch + 2 * j + 1) as u32 })) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid); let _ = stmatrix_sites[ch];
    }
    assert(g.epi.warps_done[cw] == ch as nat && !g.epi.s2g_issued && pre.pending_stores.len() == 0) by {
        reveal(wg_epi_inv); reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
        let wd = g.epi.warps_done[cw];
        assert(pre.threads[leader + 0].pc == sm.pc as nat);
        if ch > 0 { let _ = stmatrix_sites[ch - 1]; }
        assert(!g.epi.epi_arrived[32 * cw]);
        super::cons_frame_inv::lemma_wg_count_false_one(g.epi.epi_arrived, 32 * cw);
        assert(wg_count_false(g.epi.epi_arrived) > 0);
        assert(!wg_passed_wait(ctx.lines(), wait_pc, wait_bra_pc, plan.pcs.ret_pc, pre.threads[128]));
        assert(pre.threads[128].pc <= wait_bra_pc && pre.threads[128].pc < s2g_pc);
    }
    let wg = (1 + cwg) as nat;
    assert(pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0) by {
        reveal(wg_cons_inv);
        assert(pre.threads[leader + 0].pc == sm.pc as nat && 128 * (1 + cwg) + 32 * warp == leader);
        let _ = g.wgmma_k[cwg];
        if plan.pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (1 + cwg)].pc <= plan.pcs.cons_wgmma_wait_pc {
            assert(pre.threads[128 * (1 + cwg) + 32 * warp].pc <= plan.pcs.cons_wgmma_wait_pc);
        }
    }
    lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
    assert forall|lane: int| 0 <= lane < 32 implies {
        let th = pre.threads[leader + lane];
        &&& th.pc == sc.pc && pre.warp_branch_history[leader + lane] == pre.warp_branch_history[leader]
        &&& wgmma_reg_hazard_free(pre.pending_wgmmas, leader + lane, KernelInst::StMatrixX4B16 { addr_r: sm.addr_r, vals_r4: sm.vals, trans: false })
        &&& spec_current_r(th, sm.addr_r) == Ok(#[trigger] gm.stmatrix_row(cwg, warp, ch, lane))
        &&& (forall|i: int| 0 <= i < 4 ==> spec_current_r(th, #[trigger] sm.vals[i]) is Ok
            && (forall|h: int| 0 <= h < 2 ==> #[trigger] pre.packed_regs[leader + lane].dom().contains((sm.vals[i].id, h))))
    } by {
        let t = leader + lane;
        let ct = 32 * cw + lane;
        assert(128 + ct == t && (t / 128) as nat == wg && pre.threads[leader + 0].pc == sc.pc);
        lemma_wg_plan_env_valid(ctx, plan, t, lay.trips());
        lemma_epi_swz_addr_eq(gm, cwg, warp, ch, lane);
        reveal(wg_cons_inv); reveal(wg_epi_inv); reveal(WgSymFile::matches_thread); reveal(expected_branch_hist);
        let _ = pre.threads[128 + ct]; let _ = pre.threads[128 + 32 * cw];
        let env = wg_eval_env(ctx, plan, t, lay.trips());
        assert(env.cons_wg() == cwg && env.wg_warp() == warp && env.lane() == lane
            && env.epi_lin((32 * ch) as u32) == (64 * cwg + 16 * warp + (lane % 16)) * gm.row_bytes() + 16 * (lane / 16) + 32 * ch);
        assert forall|i: int| 0 <= i < 4 implies spec_current_r(pre.threads[t], #[trigger] sm.vals[i]) is Ok
            && (forall|h: int| 0 <= h < 2 ==> #[trigger] pre.packed_regs[t].dom().contains((sm.vals[i].id, h))) by {
            let rid = sm.vals[i].id as int;
            let _ = plan.sym_at@[pre.threads[128 + ct].pc as int].r[rid];
        }
    }
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, ctx.n_threads());
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    assert forall|p: int| 0 <= p < 32 implies {
        let r = #[trigger] gm.stmatrix_row(cwg, warp, ch, p);
        &&& smem_free_of_pending_loads(pre.pending_loads, r, 16)
        &&& smem_free_of_unread_stores(pre.pending_stores, r, 16)
        &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, r, 16)
        &&& (forall|a: int| r <= a < r + 16 ==> #[trigger] smem_byte_writable(vc_w, acq_w, pre, a, false))
    } by {
        let r = gm.stmatrix_row(cwg, warp, ch, p);
        let (l0, i0, h0) = warp_mat::matrix_slot(false, p, 0);
        lemma_stmatrix_coord_bijection(gm, cwg, warp, ch, l0, i0, h0);
        assert(gm.epi_base <= r && r + 16 <= gm.epi_base + gm.epi_bytes()) by {
            let (l7, i7, h7) = warp_mat::matrix_slot(false, p, 7);
            lemma_stmatrix_coord_bijection(gm, cwg, warp, ch, l7, i7, h7);
        }
        assert(smem_free_of_pending_loads(pre.pending_loads, r, 16)) by {
            reveal(wg_slots_inv);
            assert forall|i: int| 0 <= i < pre.pending_loads.len() implies !spans_overlap((#[trigger] pre.pending_loads[i]).smem_addr, pre.pending_loads[i].total_bytes, r, 16) by {
                let ld = pre.pending_loads[i];
                let si = choose|si: nat| #![trigger g.slots[si as int]] si < lay.stages as nat && match g.slots[si as int] {
                    SlotPhase::Filling { a_issued, b_issued, a_done, b_done, .. } =>
                        (a_issued && !a_done && ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes == lay.a_bytes as nat)
                        || (b_issued && !b_done && ld.smem_addr == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes == lay.b_bytes as nat),
                    _ => false,
                };
                let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            }
        }
        assert(smem_free_of_pending_wgmma(pre.pending_wgmmas, r, 16)) by {
            reveal(wg_cons_inv);
            assert forall|pi: int, r0: int| 0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi].smem_rows.contains(r0)) implies
                !spans_overlap(r0, 16, r, 16) by {
                let wg2 = pre.pending_wgmmas[pi].warpgroup;
                let cwg2 = (wg2 - 1) as int;
                let _ = g.wgmma_k[cwg2];
                super::cons_wgmma_sync::lemma_filter_elem_in_seq(pre.pending_wgmmas, |pw: PendingWgmma| pw.warpgroup == wg2, pi);
                let si = g.cons_iter[128 * cwg2] % (lay.stages as nat);
                lemma_mod_bound(g.cons_iter[128 * cwg2] as int, lay.stages as int);
                let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            }
        }
        assert forall|a: int| r <= a < r + 16 implies #[trigger] smem_byte_writable(vc_w, acq_w, pre, a, false) by {
            let col8 = (a - r) / 2;
            let (lane, i, h) = warp_mat::matrix_slot(false, p, col8);
            lemma_stmatrix_coord_bijection(gm, cwg, warp, ch, lane, i, h);
            let ai = 8 * ch + 2 * i + h;
            let (wg_row, col) = wg::d_coord(32 * warp + lane, ai);
            let r_loc = 64 * cwg + wg_row;
            let phys = gm.elem_phys(r_loc, col);
            assert(phys == r + 2 * col8 && (a == phys || a == phys + 1) && r_loc / 16 == cw && col / 16 == ch);
            reveal(wg_epi_inv); reveal(wg_prologue_inv);
            let _ = tma_swizzle_addr(gm.epi_base + (r_loc * (lay.tile_n as int) + col) * 2, epi_swizzle);
            assert(!pre.smem_tma_sync.dom().contains(a) && !pre.smem_last_reads.dom().contains(a) && !pre.smem_last_write.dom().contains(a));
            assert forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) implies !(mb <= a < mb + 8) by {
                if exists|si: nat| si < lay.stages as nat && (mb == lay.full_bar_addr(&ctx.l, ctx.place(), si) || mb == lay.empty_bar_addr(&ctx.l, ctx.place(), si)) {
                    let si = choose|si: nat| si < lay.stages as nat && (mb == lay.full_bar_addr(&ctx.l, ctx.place(), si) || mb == lay.empty_bar_addr(&ctx.l, ctx.place(), si));
                    let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
                }
            }
        }
    }
    reveal(stmatrix_step_pre);
    sc
}

/// Existence of `cta_step_warp` for consumer warp `w = 4 + cw` at `stmatrix_sites[ch].pc`.
pub proof fn lemma_cons_epi_stmatrix_exists(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, cw: int, ch: int)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 0 <= cw < 4 * (plan.layout.cons_wgs as int),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. }
            && 0 <= ch < stmatrix_sites@.len()
            && forall|lane: int| 0 <= lane < 32 ==> (#[trigger] pre.threads[128 + 32 * cw + lane]).pc == stmatrix_sites@[ch].pc as nat,
    ensures
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. }
            && exists|post: CtaState| #[trigger] cta_step_warp(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), ctx.members, pre, post, 4 + cw, stmatrix_sites@[ch].pc as nat),
{
    let sc = lemma_cons_epi_stmatrix_pre(ctx, plan, pre, g, cw, ch);
    match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } => {
            let sm = stmatrix_sites@[ch];
            assert(4 + 4 * sc.cwg + sc.warp == 4 + cw);
            let _ = lemma_epi_stmatrix_exists(sc, pre, sm.addr_r, sm.vals);
        },
        _ => {},
    }
}

/// Preservation of `wg_cta_inv` across consumer warp `w = 4 + cw`'s `StMatrixX4B16` step at chunk `ch`.
#[verifier::rlimit(60)]
pub proof fn lemma_cons_epi_stmatrix_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    cw: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 0 <= cw < 4 * (plan.layout.cons_wgs as int),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. }
            && exists|ch: int| 0 <= ch < stmatrix_sites@.len()
                && #[trigger] cta_step_warp(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), ctx.members, pre, post, 4 + cw, stmatrix_sites@[ch].pc as nat),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let leader = 128 + 32 * cw;
    let (epi_bar_region, epi_off, epi_bytes, epi_swizzle, stmatrix_sites) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, epi_swizzle, stmatrix_sites, .. } =>
            (epi_bar_region, epi_off, epi_bytes, epi_swizzle, stmatrix_sites@),
        _ => (0u32, 0u32, 0u32, verikernel_model::launch::SwizzleKind::Linear, Seq::empty()),
    };
    let ch = choose|ch: int| 0 <= ch < stmatrix_sites.len()
        && #[trigger] cta_step_warp(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), ctx.members, pre, post, 4 + cw, stmatrix_sites[ch].pc as nat);
    let sm = stmatrix_sites[ch];
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads())
        && (forall|lane: int| 0 <= lane < 32 ==> (#[trigger] pre.threads[leader + lane]).pc == sm.pc as nat)) by {
        reveal(wg_cta_inv); reveal(wg_prologue_inv); reveal(cta_step_warp);
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] pre.threads[leader + lane]).pc == sm.pc as nat by {
            assert(pre.threads.subrange(leader, leader + 32)[lane] == pre.threads[leader + lane]);
        }
    }
    let sc = lemma_cons_epi_stmatrix_pre(ctx, plan, pre, g, cw, ch);
    assert(4 + 4 * sc.cwg + sc.warp == 4 + cw);
    lemma_epi_stmatrix_unpack(sc, pre, post, sm.addr_r, sm.vals);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let r_seq = Seq::new(32, |p: int| gm.stmatrix_row(sc.cwg, sc.warp, ch, p));
    let fp = warp_mat::footprint(r_seq);
    assert(plan.sym_at@[sm.pc as int + 1] == plan.sym_at@[sm.pc as int]) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid); let _ = stmatrix_sites[ch];
    }
    let g2 = WgGhost { epi: EpiGhost { warps_done: g.epi.warps_done.update(cw, (ch + 1) as nat), ..g.epi }, ..g };
    assert(cta_threads_well_formed(post)) by { reveal(wg_cta_inv); reveal(wg_prologue_inv); lemma_wg_pc_advance_wf(pre, post, ctx.n_threads()); }
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
        reveal(wg_cta_inv); reveal(wg_cons_inv); reveal(WgSymFile::matches_thread);
        assert forall|si: nat, a: int| si < lay.stages as nat && (lay.slot_a_addr(&ctx.l, ctx.place(), si) <= a < lay.slot_a_addr(&ctx.l, ctx.place(), si) + (lay.a_bytes as int)
            || lay.slot_b_addr(&ctx.l, ctx.place(), si) <= a < lay.slot_b_addr(&ctx.l, ctx.place(), si) + (lay.b_bytes as int)) implies !fp.contains(a) && !fp.contains(a - 1) by {
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            if fp.contains(a) || fp.contains(a - 1) {
                let b = if fp.contains(a) { a } else { a - 1 };
                let p = choose|p: int| 0 <= p < 32 && r_seq[p] <= b < r_seq[p] + 16;
                let (l0, i0, h0) = warp_mat::matrix_slot(false, p, 0);
                let (l7, i7, h7) = warp_mat::matrix_slot(false, p, 7);
                lemma_stmatrix_coord_bijection(gm, sc.cwg, sc.warp, ch, l0, i0, h0);
                lemma_stmatrix_coord_bijection(gm, sc.cwg, sc.warp, ch, l7, i7, h7);
            }
        }
        assert forall|cwg2: int| 0 <= cwg2 < lay.cons_wgs as int
            && pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2)].pc <= pcs.cons_wgmma_wait_pc implies
            #[trigger] post.wgmma_unfenced_f[1 + cwg2] == pre.wgmma_unfenced_f[1 + cwg2] by {
            if cwg2 == sc.cwg {
                super::cons_inv_intro::lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg2);
                if g.wgmma_k[cwg2] < lay.k_steps as nat { let _ = pcs.cons_wgmma_pcs@[g.wgmma_k[cwg2] as int]; }
                assert(pre.threads[leader + 0].pc == sm.pc as nat && 128 * (1 + cwg2) + 32 * sc.warp == leader);
            }
        }
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv);
        let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
        let eaddr = gm.epi_base;
        let clk_w = vclock_join_range(pre.vclock, leader, leader + 32, ctx.n_threads())[leader] + 1;
        assert forall|cw2: int| 0 <= cw2 < 4 * (lay.cons_wgs as int) implies {
            let wd = #[trigger] g2.epi.warps_done[cw2];
            &&& wd <= stmatrix_sites.len()
            &&& (forall|lane: int, ch2: int| 0 <= lane < 32 && 0 <= ch2 < stmatrix_sites.len()
                ==> (ch2 < wd <==> (#[trigger] post.threads[128 + 32 * cw2 + lane]).pc > (#[trigger] stmatrix_sites[ch2]).pc))
        } by {
            if cw2 == cw {
                assert forall|lane: int, ch2: int| 0 <= lane < 32 && 0 <= ch2 < stmatrix_sites.len() implies
                    (ch2 < ch + 1 <==> (#[trigger] post.threads[128 + 32 * cw2 + lane]).pc > (#[trigger] stmatrix_sites[ch2]).pc) by {
                    if ch2 < ch { lemma_stmatrix_sites_strict(stmatrix_sites, ch2, ch); }
                    else if ch2 > ch { lemma_stmatrix_sites_strict(stmatrix_sites, ch, ch2); }
                }
            }
        }
        assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies
            wg_epi_tma_thread_ok(ctx, plan, post, g2, ct) by { let _ = pre.threads[128 + ct]; }
        assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) implies !#[trigger] post.smem_tma_sync.dom().contains(a) && !post.smem_last_reads.dom().contains(a) by {
            if fp.contains(a) || fp.contains(a - 1) {
                let b = if fp.contains(a) { a } else { a - 1 };
                let p = choose|p: int| 0 <= p < 32 && r_seq[p] <= b < r_seq[p] + 16;
                let (lane, i, h) = warp_mat::matrix_slot(false, p, (b - r_seq[p]) / 2);
                let _ = warp_mat::matrix_coord(false, lane, i, h);
            }
        }
        assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_last_write.dom().contains(a) implies {
            let (w, clk) = post.smem_last_write[a];
            128 <= (w as int) < ctx.n_threads() && clk <= post.vclock[w as int][w as int]
                && (g2.epi.epi_arrived[(w as int) - 128] ==> post.barrier_phase_vclock.dom().contains((eb, 0nat)) && clk <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
        } by {
            if fp.contains(a) || fp.contains(a - 1) {
                let b = if fp.contains(a) { a } else { a - 1 };
                let p = choose|p: int| 0 <= p < 32 && r_seq[p] <= b < r_seq[p] + 16;
                let (lane, i, h) = warp_mat::matrix_slot(false, p, (b - r_seq[p]) / 2);
                let _ = warp_mat::matrix_coord(false, lane, i, h);
                assert(post.vclock[leader][leader] == clk_w && !g2.epi.epi_arrived[leader - 128]);
            } else {
                let (w, _) = pre.smem_last_write[a];
                assert(post.vclock[w as int][w as int] >= pre.vclock[w as int][w as int]);
            }
        }
        assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
            let o = post.smem_unpublished_generic[a];
            128 <= (o as int) < ctx.n_threads() && !g2.epi.fenced[(o as int) - 128]
                && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o as int, a)
        } by {
            reveal(spec_smem_write_observed);
            if fp.contains(a) || fp.contains(a - 1) {
                let b = if fp.contains(a) { a } else { a - 1 };
                let p = choose|p: int| 0 <= p < 32 && r_seq[p] <= b < r_seq[p] + 16;
                let (lane, i, h) = warp_mat::matrix_slot(false, p, (b - r_seq[p]) / 2);
                let _ = warp_mat::matrix_coord(false, lane, i, h);
                assert(post.vclock[leader + lane][leader] == clk_w && !g2.epi.fenced[32 * cw + lane]);
            } else {
                let o = pre.smem_unpublished_generic[a];
                let (w, _) = pre.smem_last_write[a];
                assert(post.vclock[o as int][w as int] >= pre.vclock[o as int][w as int]);
            }
        }
        assert forall|r_loc: int, c_loc: int|
            #![trigger tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle)]
            0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) implies {
            let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
            let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
            let phys = tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle);
            let exact_c = contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat);
            if (c_loc / 16) < g2.epi.warps_done[r_loc / 16] {
                &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
                &&& post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1)
                &&& wg_out_bytes_ok(ctx, plan, row, col, seq![post.smem[phys], post.smem[phys + 1]])
                &&& smem_ideal_typed(verimath_model::opspec::Storage::Bf16, post.smem_ideal, phys) == Some(exact_c)
            } else {
                !post.smem_last_write.dom().contains(phys) && !post.smem_last_write.dom().contains(phys + 1)
            }
        } by {
            let (cwg2, warp2, ch2, lane, i, h) = lemma_epi_cell_owner(gm, r_loc, c_loc);
            let phys = gm.elem_phys(r_loc, c_loc);
            let (p, col8) = warp_mat::matrix_coord(false, lane, i, h);
            assert(r_loc / 16 == 4 * cwg2 + warp2 && c_loc / 16 == ch2);
            if 4 * cwg2 + warp2 == cw && ch2 == ch {
                let ct = 32 * cw + lane;
                let word = spec_current_r(pre.threads[leader + lane], sm.vals[i])->Ok_0;
                super::cons_epi_tma_cvt::lemma_u32_bf16_halves_bytes(word);
                let hbits = bf16_half(word as u32, h) as int;
                assert(pre.threads[128 + ct] == pre.threads[leader + lane]);
                let _ = plan.sym_at@[pre.threads[128 + ct].pc as int].r[sm.vals[i].id as int];
                assert(seq![post.smem[phys], post.smem[phys + 1]] =~= if h == 0 {
                    seq![word % 256, (word / 256) % 256]
                } else {
                    seq![(word / 65536) % 256, (word / 16777216) % 256]
                });
            } else {
                assert(!fp.contains(phys) && !fp.contains(phys - 1) && !fp.contains(phys + 1)) by {
                    if fp.contains(phys) || fp.contains(phys - 1) || fp.contains(phys + 1) {
                        let b = if fp.contains(phys) { phys } else if fp.contains(phys - 1) { phys - 1 } else { phys + 1 };
                        let p0 = choose|p0: int| 0 <= p0 < 32 && r_seq[p0] <= b < r_seq[p0] + 16;
                        lemma_stmatrix_rows_disjoint(gm, (cwg2, warp2, ch2, p), (sc.cwg, sc.warp, ch, p0));
                    }
                }
                assert(seq![post.smem[phys], post.smem[phys + 1]] =~= seq![pre.smem[phys], pre.smem[phys + 1]]);
            }
        }
        lemma_wg_epi_tma_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    g2
}

} // verus!
