//! Matrix store geometry, disjointness and address bounds.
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

/// Shared geometry validity and arena/barrier/ring-slot disjointness for `TmaStoreS2g` epilogue.
pub proof fn lemma_wg_epi_geom_valid(ctx: WgCtx, plan: WgPlan) -> (res: (WgEpiGeom, SharedRange))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        plan.epilogue is TmaStoreS2g,
    ensures
        ({
            let (gm, range) = res;
            let lay = plan.layout;
            match plan.epilogue {
                WgEpiloguePlan::TmaStoreS2g {
                    epi_bar_region,
                    epi_off,
                    epi_bytes,
                    epi_swizzle,
                    ..
                } => {
                    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
                    epi_off as int);
                    &&& gm == WgEpiGeom {
                        epi_base: eaddr,
                        cons_wgs: lay.cons_wgs as int,
                        tile_n: lay.tile_n as int,
                        sw: epi_swizzle,
                    }
                    &&& gm.valid() && gm.epi_bytes() == epi_bytes as int
                    &&& placement::general_binding(&ctx.l, ctx.place(), lay.arena_region) == Some(
                        range,
                    )
                    &&& placement::general_binding(&ctx.l, ctx.place(), epi_bar_region) is Some
                    &&& placement::general_binding(
                        &ctx.l,
                        ctx.place(),
                        epi_bar_region,
                    )->Some_0.bytes >= 8
                    &&& range.base <= eaddr && eaddr + (epi_bytes as int) <= range.base
                        + range.bytes && range.base + range.bytes <= 4294967296
                    &&& eb % 8 == 0 && !spans_overlap(eb, 8, eaddr, epi_bytes as nat)
                    &&& (forall|si: nat|
                        si < lay.stages as nat ==> {
                            let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
                            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
                            &&& fm != eb && em != eb
                            &&& !spans_overlap(fm, 8, eaddr, epi_bytes as nat) && !spans_overlap(
                                em,
                                8,
                                eaddr,
                                epi_bytes as nat,
                            )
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
            assert(wg_shared_region_ok(
                &ctx.l,
                lay.arena_region,
                false,
                align,
                (epi_off as nat) + (epi_bytes as nat),
                1048576,
            ) && wg_shared_region_ok(&ctx.l, epi_bar_region, true, 8, 8, 1048576) && lay.full_region
                != lay.arena_region && lay.empty_region != lay.arena_region && wg_shared_region_ok(
                &ctx.l,
                lay.full_region,
                true,
                8,
                lay.stages as nat * 8,
                1048576,
            ) && wg_shared_region_ok(
                &ctx.l,
                lay.empty_region,
                true,
                8,
                lay.stages as nat * 8,
                1048576,
            ) && epi_bar_region != lay.arena_region && epi_bar_region != lay.full_region
                && epi_bar_region != lay.empty_region && (epi_bytes as int) == 2 * (
            lay.tile_m as int) * (lay.tile_n as int) && epi_bytes > 0 && epi_off % 128 == 0 && (
            epi_off as int) % tma_base_align(epi_swizzle) == 0
                && !matches!(epi_swizzle, verikernel_model::launch::SwizzleKind::Pad16B)
                && tma_box_row_bytes_valid(epi_swizzle, 2 * (lay.tile_n as int)) && (align == 16
                || align == 128 || align == 256 || align == 512 || align == 1024)) by {
                reveal(wg_plan_valid);
                reveal(wg_layout_valid);
                assert(epi_bytes > 0) by (nonlinear_arith)
                    requires
                        (epi_bytes as int) == 2 * (lay.tile_m as int) * (lay.tile_n as int),
                        lay.tile_m >= 64,
                        lay.tile_n >= 32,
                ;
            }
            lemma_wg_shared_binding(
                &ctx.l,
                ctx.place(),
                lay.arena_region,
                align,
                (epi_off as nat) + (epi_bytes as nat),
                1048576,
            );
            lemma_wg_shared_binding(&ctx.l, ctx.place(), epi_bar_region, 8, 8, 1048576);
            lemma_wg_shared_binding(
                &ctx.l,
                ctx.place(),
                lay.full_region,
                8,
                lay.stages as nat * 8,
                1048576,
            );
            lemma_wg_shared_binding(
                &ctx.l,
                ctx.place(),
                lay.empty_region,
                8,
                lay.stages as nat * 8,
                1048576,
            );
            lemma_wg_distinct_regions_disjoint(
                &ctx.l,
                ctx.place(),
                epi_bar_region,
                lay.arena_region,
            );
            lemma_wg_distinct_regions_disjoint(
                &ctx.l,
                ctx.place(),
                epi_bar_region,
                lay.full_region,
            );
            lemma_wg_distinct_regions_disjoint(
                &ctx.l,
                ctx.place(),
                epi_bar_region,
                lay.empty_region,
            );
            lemma_wg_distinct_regions_disjoint(
                &ctx.l,
                ctx.place(),
                lay.full_region,
                lay.arena_region,
            );
            lemma_wg_distinct_regions_disjoint(
                &ctx.l,
                ctx.place(),
                lay.empty_region,
                lay.arena_region,
            );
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
                    requires
                        eaddr == rb + eo,
                        rb == ba * (rb / ba),
                        eo == ba * (eo / ba),
                ;
                lemma_mod_multiples_basic(rb / ba + eo / ba, ba);
                lemma_fundamental_div_mod(rb, 16);
                lemma_fundamental_div_mod(eo, 16);
                assert(eaddr == (rb / 16 + eo / 16) * 16) by (nonlinear_arith)
                    requires
                        eaddr == rb + eo,
                        rb == 16 * (rb / 16),
                        eo == 16 * (eo / 16),
                ;
                lemma_mod_multiples_basic(rb / 16 + eo / 16, 16);
            }
            let gm = WgEpiGeom {
                epi_base: eaddr,
                cons_wgs: lay.cons_wgs as int,
                tile_n: lay.tile_n as int,
                sw: epi_swizzle,
            };
            assert forall|si: nat| si < lay.stages as nat implies {
                let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
                let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
                &&& fm != region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0
                &&& em != region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0
                &&& !spans_overlap(fm, 8, eaddr, epi_bytes as nat) && !spans_overlap(
                    em,
                    8,
                    eaddr,
                    epi_bytes as nat,
                )
                &&& !spans_overlap(sa, lay.a_bytes as nat, eaddr, epi_bytes as nat)
                &&& !spans_overlap(sb, lay.b_bytes as nat, eaddr, epi_bytes as nat)
            } by {
                let _ = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            }
            (gm, range)
        },
        _ => (
            WgEpiGeom {
                epi_base: 0,
                cons_wgs: 1,
                tile_n: 32,
                sw: verikernel_model::launch::SwizzleKind::Linear,
            },
            SharedRange { base: 0, bytes: 0 },
        ),
    }
}

/// Strictly increasing `stmatrix_sites` PCs (`sites[i].pc < sites[j].pc` for `i < j`).
pub proof fn lemma_stmatrix_sites_strict(sites: Seq<super::super::WgStMatrixSite>, i: int, j: int)
    requires
        0 <= i < j < sites.len(),
        forall|k: int| 0 < k < sites.len() ==> sites[k - 1].pc < (#[trigger] sites[k]).pc,
    ensures
        sites[i].pc < sites[j].pc,
    decreases j - i,
{
    if i + 1 < j {
        lemma_stmatrix_sites_strict(sites, i, j - 1);
        let _ = sites[j];
    } else {
        let _ = sites[j];
    }
}

/// Establish `stmatrix_step_pre` for consumer warp `w = 4 + cw` at `stmatrix_sites[ch].pc`.
#[verifier::rlimit(40)]
pub proof fn lemma_matrix_address(gm: WgEpiGeom, cwg: int, warp: int, ch: int, p: int, z: int)
    requires
        gm.valid(),
        0 <= cwg < gm.cons_wgs,
        0 <= warp < 4,
        0 <= ch < gm.tile_n / 16,
        0 <= p < 32,
        0 <= z < 8,
    ensures
        ({
            let (lane, i, h) = warp_mat::matrix_slot(false, p, z);
            let (rr, col) = wg::d_coord(32 * warp + lane, 8 * ch + 2 * i + h);
            let row = 64 * cwg + rr;
            let r = gm.stmatrix_row(cwg, warp, ch, p);
            &&& 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 && warp_mat::matrix_coord(
                false,
                lane,
                i,
                h,
            ) == (p, z)
            &&& 0 <= row < gm.tile_m() && 0 <= col < gm.tile_n && row / 16 == 4 * cwg + warp && col
                / 16 == ch
            &&& gm.epi_base <= r && r + 16 <= gm.epi_base + gm.epi_bytes() && r % 16 == 0
            &&& gm.elem_phys(row, col) == r + 2 * z
        }),
{
    hide(tma_swizzle_addr);
    let (lane, i, h) = warp_mat::matrix_slot(false, p, z);
    assert(lane / 4 == p % 8 && lane % 4 == z / 2 && i == p / 8 && h == z % 2);
    assert(warp_mat::matrix_coord(false, lane, i, h) == (p, z));
    lemma_stmatrix_coord_bijection(gm, cwg, warp, ch, lane, i, h);
}

} // verus!
