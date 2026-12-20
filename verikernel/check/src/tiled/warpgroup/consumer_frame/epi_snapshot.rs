//! Byte mapping and readiness of the shared-memory snapshot.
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
use super::cons_epi_tma_sync::*;
use super::cons_frame_inv::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_cvt_fence::*;
use super::epi_geom::*;
use super::epi_tma_issue::*;
use super::epi_tma_service::*;
use super::matrix_inputs::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreParamKind;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{Access, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

#[verifier::rlimit(40)]
proof fn lemma_physical_byte(gm: WgEpiGeom, a: int) -> (rc: (int, int))
    requires
        gm.valid(),
        gm.epi_base <= a < gm.epi_base + gm.epi_bytes(),
    ensures
        0 <= rc.0 < gm.tile_m(),
        0 <= rc.1 < gm.tile_n,
        gm.elem_phys(rc.0, rc.1) <= a <= gm.elem_phys(rc.0, rc.1) + 1,
{
    hide(tma_swizzle_addr);
    let eaddr = gm.epi_base;
    let epi_swizzle = gm.sw;
    let epi_bytes = gm.epi_bytes();
    let p2 = a - (a % 2);
    let lin2 = tma_swizzle_addr(p2, epi_swizzle);
    assert(gm.epi_bytes() == 2 * (gm.tile_m() * gm.tile_n)) by (nonlinear_arith)
        requires
            gm.epi_bytes() == 2 * gm.tile_m() * gm.tile_n,
    ;
    assert(eaddr % 2 == 0 && p2 % 2 == 0);
    assert(0 <= (p2 - eaddr) / 2 < gm.tile_m() * gm.tile_n);
    let (pr, pc) = lemma_epi_linear_elem(gm, (p2 - eaddr) / 2);
    assert(eaddr + (p2 - eaddr) / 2 * 2 == p2);
    assert(lin2 == gm.elem_phys(pr, pc));
    assert(eaddr <= lin2 && lin2 + 2 <= eaddr + epi_bytes);
    crate::tiled::pipeline_ring::lemma_tma_swizzle_involution(epi_swizzle, p2);
    crate::tiled::pipeline_ring::lemma_tma_swizzle_eq_lin_chunk(epi_swizzle, p2);
    assert(eaddr <= lin2 && lin2 + 2 <= eaddr + (epi_bytes as int) && (lin2 - eaddr) % 2 == 0);
    let k = (lin2 - eaddr) / 2;
    assert(0 <= k < gm.tile_m() * gm.tile_n && eaddr + k * 2 == lin2);
    let (r_loc, c_loc) = lemma_epi_linear_elem(gm, k);
    assert(gm.elem_phys(r_loc, c_loc) == p2 && (a == p2 || a == p2 + 1));
    (r_loc, c_loc)
}

/// Helper: when `wg_count_false(g.epi.epi_arrived) == 0`, every consumer warp finished all
/// `stmatrix` chunks, every consumer fenced, and `epi_smem_ready` holds for the full tile.
#[verifier::rlimit(80)]
pub proof fn lemma_epi_all_arrived_smem_ready(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
) -> (sc: WgS2gCtx)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        g.bar_done,
        plan.epilogue is TmaStoreS2g,
        wg_count_false(g.epi.epi_arrived) == 0,
    ensures
        ({
            let lay = plan.layout;
            match plan.epilogue {
                WgEpiloguePlan::TmaStoreS2g {
                    epi_bar_region,
                    epi_off,
                    epi_bytes,
                    epi_swizzle,
                    c_map_id,
                    c_param_id,
                    ..
                } => {
                    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
                    epi_off as int);
                    let gm = WgEpiGeom {
                        epi_base: eaddr,
                        cons_wgs: lay.cons_wgs as int,
                        tile_n: lay.tile_n as int,
                        sw: epi_swizzle,
                    };
                    &&& sc == WgS2gCtx {
                        s: ctx.s,
                        l: ctx.l,
                        inp: ctx.inp,
                        place: ctx.place(),
                        lines: ctx.lines(),
                        members: ctx.members,
                        region_id: lay.arena_region,
                        map_id: c_map_id,
                        param_id: c_param_id,
                        geom: gm,
                    }
                    &&& gm.valid() && epi_smem_ready(gm, st)
                    &&& (forall|a: int|
                        eaddr <= a < eaddr + (epi_bytes as int) ==> {
                            &&& #[trigger] st.smem.dom().contains(a)
                            &&& !st.smem_unpublished_generic.dom().contains(a)
                            &&& !st.smem_tma_sync.dom().contains(a)
                            &&& (st.smem_last_write.dom().contains(a) ==> {
                                let (w, clk) = st.smem_last_write[a];
                                128 <= (w as int) < ctx.n_threads()
                                    && st.barrier_phase_vclock.dom().contains((eb, 0nat)) && clk
                                    <= st.barrier_phase_vclock[(eb, 0nat)][w as int]
                            })
                        })
                    &&& (forall|r_loc: int, c_loc: int|
                        0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) ==> {
                            let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int)
                                + r_loc;
                            let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int)
                                + c_loc;
                            let phys = #[trigger] gm.elem_phys(r_loc, c_loc);
                            &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
                            &&& st.smem.dom().contains(phys) && st.smem.dom().contains(phys + 1)
                            &&& wg_out_bytes_ok(
                                ctx,
                                plan,
                                row,
                                col,
                                seq![st.smem[phys], st.smem[phys + 1]],
                            )
                            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                                contraction_exact_cut(
                                    &ctx.inp,
                                    lay.lhs_buf as int,
                                    lay.rhs_buf as int,
                                    Seq::empty(),
                                    row,
                                    col,
                                    lay.k_val as nat,
                                ),
                            )
                        })
                },
                _ => false,
            }
        }),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let (epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, c_param_id, stmatrix_sites) =
        match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            c_map_id,
            c_param_id,
            stmatrix_sites,
            ..
        } => (
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            c_map_id,
            c_param_id,
            stmatrix_sites@,
        ),
        _ => (
            0u32,
            0u32,
            0u32,
            verikernel_model::launch::SwizzleKind::Linear,
            0u32,
            0u32,
            Seq::empty(),
        ),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    assert(stmatrix_sites.len() == lay.num_acc() / 8 && lay.num_acc() / 8 == (lay.tile_n as int)
        / 16) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
    assert forall|ct: int| 0 <= ct < lay.cons_threads() implies g.epi.epi_arrived[ct]
        && g.epi.fenced[ct] by {
        if !g.epi.epi_arrived[ct] {
            lemma_wg_count_false_one(g.epi.epi_arrived, ct);
        }
        let _ = st.threads[128 + ct];
    }
    assert forall|cw: int| 0 <= cw < 4 * (lay.cons_wgs as int) implies (
    #[trigger] g.epi.warps_done[cw]) == stmatrix_sites.len() by {
        let wd = g.epi.warps_done[cw];
        if wd < stmatrix_sites.len() {
            assert(g.epi.epi_arrived[32 * cw]);
            assert(st.threads[128 + 32 * cw].pc > plan.epilogue->TmaStoreS2g_arr_pc);
            assert(st.threads[128 + 32 * cw + 0].pc > stmatrix_sites[wd as int].pc);
        }
    }
    assert forall|r_loc: int, c_loc: int|
        0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) implies {
        let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
        let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
        let phys = #[trigger] gm.elem_phys(r_loc, c_loc);
        &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
        &&& st.smem.dom().contains(phys) && st.smem.dom().contains(phys + 1)
        &&& wg_out_bytes_ok(ctx, plan, row, col, seq![st.smem[phys], st.smem[phys + 1]])
        &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
            contraction_exact_cut(
                &ctx.inp,
                lay.lhs_buf as int,
                lay.rhs_buf as int,
                Seq::empty(),
                row,
                col,
                lay.k_val as nat,
            ),
        )
    } by {
        assert((c_loc / 16) < g.epi.warps_done[r_loc / 16]);
        let _ = tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle);
    }
    assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) implies {
        &&& #[trigger] st.smem.dom().contains(a)
        &&& !st.smem_unpublished_generic.dom().contains(a)
        &&& !st.smem_tma_sync.dom().contains(a)
        &&& (st.smem_last_write.dom().contains(a) ==> {
            let (w, clk) = st.smem_last_write[a];
            128 <= (w as int) < ctx.n_threads() && st.barrier_phase_vclock.dom().contains(
                (eb, 0nat),
            ) && clk <= st.barrier_phase_vclock[(eb, 0nat)][w as int]
        })
    } by {
        assert(!st.smem_tma_sync.dom().contains(a));
        if st.smem_last_write.dom().contains(a) {
            assert(g.epi.epi_arrived[st.smem_last_write[a].0 as int - 128]);
        }
        if st.smem_unpublished_generic.dom().contains(a) {
            assert(g.epi.fenced[st.smem_unpublished_generic[a] as int - 128]);
        }
        let (r, c) = lemma_physical_byte(gm, a);
        assert(st.smem.dom().contains(gm.elem_phys(r, c)) && st.smem.dom().contains(
            gm.elem_phys(r, c) + 1,
        ));
    }
    reveal(epi_smem_ready);
    assert forall|row: int, col: int| 0 <= row < gm.tile_m() && 0 <= col < gm.tile_n implies {
        let phys = #[trigger] gm.elem_phys(row, col);
        0 <= st.smem[phys] < 256 && 0 <= st.smem[phys + 1] < 256
    } by {
        let phys = gm.elem_phys(row, col);
        reveal(wg_out_bytes_ok);
        let bytes = seq![st.smem[phys], st.smem[phys + 1]];
        assert(0 <= bytes[0] < 256 && 0 <= bytes[1] < 256);
    }
    WgS2gCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
        region_id: lay.arena_region,
        map_id: c_map_id,
        param_id: c_param_id,
        geom: gm,
    }
}

} // verus!
