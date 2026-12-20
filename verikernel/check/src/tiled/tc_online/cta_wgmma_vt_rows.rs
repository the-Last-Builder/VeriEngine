//! Row addresses and disjointness for transpose matrix instructions.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_smem_reads::*;
use super::cta_wgmma_spec::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_frame::*;
use super::cta_wgmma_vt_model::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use super::types::*;
use super::v_transpose_addr::*;
use super::v_transpose_hopper::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Bundled `VtWarpEnv` for a `TcCtaCtx`.
pub open spec fn hopper_vt_env(ctx: TcCtaCtx) -> VtWarpEnv {
    VtWarpEnv {
        l: ctx.l, svc: ctx.svc, c: ctx.c, place: ctx.place(),
        lines: ctx.lines(), contexts: ctx.members(),
    }
}

/// Bundled `TransposeWarpCtx` for warp `gw` over the CTA SMEM arena.
pub open spec fn hopper_vt_tctx(ctx: TcCtaCtx, gw: int) -> TransposeWarpCtx {
    let rar = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
    TransposeWarpCtx {
        l: ctx.l, svc: ctx.svc, c: ctx.c, place: ctx.place(),
        lines: ctx.lines(), contexts: ctx.members(), g: gw,
        rid_v: ctx.geo().arena_region, rid_vt: ctx.geo().arena_region,
        range_v: rar, range_vt: rar,
    }
}

/// Exact Hopper `TransposeTileSpec` validity, provider-row agreement with `swz_step_ok`,
/// 16B bounds, disjoint `stmatrix` rows, and disjointness from all other `V_T` cells.
proof fn lemma_vt_row_bounds(ctx: TcCtaCtx, cs: nat, strip: int, j: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        cs < ctx.geo().stages,
        0 <= strip < (ctx.geo().feat_dim / 16) as int && 0 <= j < 4,
    ensures
        ({
            let spec = hopper_vt_spec(ctx, cs, strip, j);
            let dh = strip / 4;
            let v_base = ctx.v_slot_addr(cs, dh);
            let vt_base = ctx.vt_base();
            let r_ld = Seq::new(32, |p: int| spec.hopper_ld_row(p));
            let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
            &&& spec.hopper_valid()
            &&& warp_mat::disjoint_rows(r_st)
            &&& (forall|p: int| #![trigger r_ld[p]] #![trigger r_st[p]] 0 <= p < 32 ==> {
                let src_row = 16 * j + (p % 16);
                let src_col = (strip % 4) * 32 + (p / 16) * 16;
                let dst_row = 16 * strip + (p % 8) + (p / 16) * 8;
                let dst_col = 32 * j + ((p / 8) % 2) * 16;
                &&& r_ld[p] == tma_swizzle_addr(v_base + src_row * 128 + src_col, SwizzleKind::Xor128B)
                &&& r_st[p] == tma_swizzle_addr(vt_base + dst_row * 128 + dst_col, SwizzleKind::Xor128B)
                &&& r_ld[p] % 16 == 0 && v_base <= r_ld[p] && r_ld[p] + 16 <= v_base + 8192
                &&& r_st[p] % 16 == 0 && vt_base <= r_st[p] && r_st[p] + 16 <= vt_base + (ctx.geo().feat_dim as int) * 128
            })
            &&& (forall|dj: int, dd: int| #![trigger spec.v_addr(dj, dd)] #![trigger spec.vt_addr(dd, dj)] 0 <= dj < 16 && 0 <= dd < 16 ==> {
                &&& spec.v_addr(dj, dd) == tc_swz_half_addr(v_base, 16 * j + dj, 16 * (strip % 4) + dd)
                &&& spec.vt_addr(dd, dj) == tc_swz_half_addr(vt_base, 16 * strip + dd, 16 * j + dj)
            })
        }),
{
    hide(tma_swizzle_addr);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_arena_disjoint(ctx);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let dh = strip / 4;
    let v_base = ctx.v_slot_addr(cs, dh);
    let vt_base = ctx.vt_base();
    touch(ctx.k_slot_addr(cs, dh));
    assert(0 <= dh < ctx.geo().d_halves as int && v_base % 1024 == 0 && vt_base % 1024 == 0);
    assert((vt_base + 8192 * dh) % 1024 == 0) by {
        lemma_fundamental_div_mod(vt_base, 1024);
        lemma_mod_multiples_basic(vt_base / 1024 + 8 * dh, 1024);
    }
    assert(spec.hopper_valid()) by { reveal(TransposeTileSpec::hopper_valid); }
    lemma_hopper_rows_disjoint(spec);
    let r_ld = Seq::new(32, |p: int| spec.hopper_ld_row(p));
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    assert forall|p: int| #![trigger r_ld[p]] #![trigger r_st[p]] 0 <= p < 32 implies {
        let src_row = 16 * j + (p % 16);
        let src_col = (strip % 4) * 32 + (p / 16) * 16;
        let dst_row = 16 * strip + (p % 8) + (p / 16) * 8;
        let dst_col = 32 * j + ((p / 8) % 2) * 16;
        &&& r_ld[p] == tma_swizzle_addr(v_base + src_row * 128 + src_col, SwizzleKind::Xor128B)
        &&& r_st[p] == tma_swizzle_addr(vt_base + dst_row * 128 + dst_col, SwizzleKind::Xor128B)
        &&& r_ld[p] % 16 == 0 && v_base <= r_ld[p] && r_ld[p] + 16 <= v_base + 8192
        &&& r_st[p] % 16 == 0 && vt_base <= r_st[p] && r_st[p] + 16 <= vt_base + (ctx.geo().feat_dim as int) * 128
    } by {
        reveal(TransposeTileSpec::hopper_ld_row);
        reveal(TransposeTileSpec::hopper_st_row);
        reveal(TransposeTileSpec::v_addr);
        reveal(TransposeTileSpec::vt_addr);
        let (qj, qd) = spec.quad_jd(p / 8);
        assert(qj == (p / 8) % 2 && qd == p / 16 && 8 * qj + (p % 8) == p % 16);
        assert(64 * dh + 16 * (strip % 4) == 16 * strip);
        lemma_swizzle_row_in_range(SwizzleKind::Xor128B, v_base, 64, 64, 16 * j + (p % 16), 16 * (strip % 4) + 8 * qd);
        lemma_swizzle_row_in_range(SwizzleKind::Xor128B, vt_base + 8192 * dh, 64, 64, 16 * (strip % 4) + 8 * qd + (p % 8), 16 * j + 8 * qj);
    }
    assert forall|dj: int, dd: int| #![trigger spec.v_addr(dj, dd)] #![trigger spec.vt_addr(dd, dj)] 0 <= dj < 16 && 0 <= dd < 16 implies
        spec.v_addr(dj, dd) == tc_swz_half_addr(v_base, 16 * j + dj, 16 * (strip % 4) + dd)
        && spec.vt_addr(dd, dj) == tc_swz_half_addr(vt_base, 16 * strip + dd, 16 * j + dj) by {
        reveal(TransposeTileSpec::v_addr);
        reveal(TransposeTileSpec::vt_addr);
        assert(8192 * dh + 128 * (16 * (strip % 4) + dd) == 128 * (16 * strip + dd));
    }
}

/// The store footprint includes both bytes of each aligned half.
proof fn lemma_st_bytes_bounded(rows: Seq<int>, lo: int, hi: int)
    requires
        forall|p: int| 0 <= p < 32 ==> lo <= (#[trigger] rows[p]) && rows[p] + 16 <= hi && rows[p] % 16 == 0,
    ensures ({
        let fp = warp_mat::footprint(rows);
        let wb = fp.union(fp.map(|a: int| a + 1));
        forall|a: int| #[trigger] wb.contains(a) ==> lo <= a < hi
    }),
{
    let fp = warp_mat::footprint(rows);
    let wb = fp.union(fp.map(|a: int| a + 1));
    assert forall|a: int| #[trigger] wb.contains(a) implies lo <= a < hi by {
        let a0 = if fp.contains(a) { a } else { a - 1 };
        assert(fp.contains(a0));
        let p = choose|p: int| 0 <= p < 32 && warp_mat::in_row(rows, p, a0);
        touch(rows[p]);
    }
}

pub proof fn lemma_hopper_vt_spec_rows(ctx: TcCtaCtx, cs: nat, strip: int, j: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        cs < ctx.geo().stages,
        0 <= strip < (ctx.geo().feat_dim / 16) as int && 0 <= j < 4,
    ensures
        ({
            let spec = hopper_vt_spec(ctx, cs, strip, j);
            let dh = strip / 4;
            let v_base = ctx.v_slot_addr(cs, dh);
            let vt_base = ctx.vt_base();
            let r_ld = Seq::new(32, |p: int| spec.hopper_ld_row(p));
            let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
            let fp_st = warp_mat::footprint(r_st);
            let wb_st = fp_st.union(fp_st.map(|a: int| a + 1));
            &&& spec.hopper_valid()
            &&& warp_mat::disjoint_rows(r_st)
            &&& (forall|p: int| #![trigger r_ld[p]] #![trigger r_st[p]] 0 <= p < 32 ==> {
                let src_row = 16 * j + (p % 16);
                let src_col = (strip % 4) * 32 + (p / 16) * 16;
                let dst_row = 16 * strip + (p % 8) + (p / 16) * 8;
                let dst_col = 32 * j + ((p / 8) % 2) * 16;
                &&& r_ld[p] == tma_swizzle_addr(v_base + src_row * 128 + src_col, SwizzleKind::Xor128B)
                &&& r_st[p] == tma_swizzle_addr(vt_base + dst_row * 128 + dst_col, SwizzleKind::Xor128B)
                &&& r_ld[p] % 16 == 0 && v_base <= r_ld[p] && r_ld[p] + 16 <= v_base + 8192
                &&& r_st[p] % 16 == 0 && vt_base <= r_st[p] && r_st[p] + 16 <= vt_base + (ctx.geo().feat_dim as int) * 128
            })
            &&& (forall|dj: int, dd: int| #![trigger spec.v_addr(dj, dd)] #![trigger spec.vt_addr(dd, dj)] 0 <= dj < 16 && 0 <= dd < 16 ==> {
                &&& spec.v_addr(dj, dd) == tc_swz_half_addr(v_base, 16 * j + dj, 16 * (strip % 4) + dd)
                &&& spec.vt_addr(dd, dj) == tc_swz_half_addr(vt_base, 16 * strip + dd, 16 * j + dj)
            })
            &&& (forall|a: int| #[trigger] wb_st.contains(a) ==> vt_base <= a < vt_base + (ctx.geo().feat_dim as int) * 128)
            &&& (forall|d2: int, j2: int| 0 <= d2 < ctx.geo().feat_dim as int && 0 <= j2 < 64
                && (d2 / 16 != strip || j2 / 16 != j) ==> {
                    let phys = #[trigger] tc_swz_half_addr(vt_base, d2, j2);
                    !wb_st.contains(phys) && !wb_st.contains(phys + 1)
                })
        }),
{
    hide(warp_mat::footprint);
    hide(warp_mat::disjoint_rows);
    hide(tc_swz_half_addr);
    hide(tma_swizzle_addr);
    lemma_vt_row_bounds(ctx, cs, strip, j);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let vt_base = ctx.vt_base();
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    lemma_st_bytes_bounded(r_st, vt_base, vt_base + (ctx.geo().feat_dim as int) * 128);
    assert forall|p: int| 0 <= p < 32 implies (#[trigger] spec.hopper_st_row(p)) % 16 == 0 by {
        touch(r_st[p]);
    }
    lemma_vt_other_cells(ctx, cs, strip, j);
}

proof fn lemma_vt_other_cells(ctx: TcCtaCtx, cs: nat, strip: int, j: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, cs < ctx.geo().stages,
        0 <= strip < (ctx.geo().feat_dim / 16) as int && 0 <= j < 4,
        ({
            let spec = hopper_vt_spec(ctx, cs, strip, j);
            &&& spec.hopper_valid()
            &&& (forall|p: int| 0 <= p < 32 ==> (#[trigger] spec.hopper_st_row(p)) % 16 == 0)
            &&& (forall|dj: int, dd: int| 0 <= dj < 16 && 0 <= dd < 16 ==>
                #[trigger] spec.vt_addr(dd, dj) == tc_swz_half_addr(ctx.vt_base(), 16 * strip + dd, 16 * j + dj))
        }),
    ensures
        ({
            let spec = hopper_vt_spec(ctx, cs, strip, j);
            let fp = warp_mat::footprint(Seq::new(32, |p: int| spec.hopper_st_row(p)));
            let wb = fp.union(fp.map(|a: int| a + 1));
            forall|d: int, c: int| 0 <= d < ctx.geo().feat_dim as int && 0 <= c < 64 && (d / 16 != strip || c / 16 != j) ==> {
                let a = #[trigger] tc_swz_half_addr(ctx.vt_base(), d, c);
                !wb.contains(a) && !wb.contains(a + 1)
            }
        }),
{
    hide(tma_swizzle_addr);
    lemma_hopper_arena_disjoint(ctx);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    let fp_st = warp_mat::footprint(r_st);
    let wb_st = fp_st.union(fp_st.map(|a: int| a + 1));
    let vt_base = ctx.vt_base();
    assert forall|d2: int, j2: int| 0 <= d2 < ctx.geo().feat_dim as int && 0 <= j2 < 64
        && (d2 / 16 != strip || j2 / 16 != j) implies {
            let phys = #[trigger] tc_swz_half_addr(vt_base, d2, j2);
            !wb_st.contains(phys) && !wb_st.contains(phys + 1)
        } by {
        lemma_vt_cell_in_span(ctx, d2, j2);
        let phys = tc_swz_half_addr(vt_base, d2, j2);
        if wb_st.contains(phys) || wb_st.contains(phys + 1) {
            let a0 = if fp_st.contains(phys) { phys } else if fp_st.contains(phys - 1) { phys - 1 }
                else if fp_st.contains(phys + 1) { phys + 1 } else { phys };
            assert(fp_st.contains(a0));
            let p = choose|p: int| 0 <= p < 32 && warp_mat::in_row(r_st, p, a0);
            touch(r_st[p]);
            assert(r_st[p] == spec.hopper_st_row(p) && r_st[p] % 16 == 0);
            let col = (a0 - r_st[p]) / 2;
            assert(a0 % 2 == 0 && a0 == phys && 0 <= col < 8);
            lemma_hopper_row_cell(spec, p, col);
            let (qj, qd) = spec.quad_jd(p / 8);
            let dd = 8 * qd + (p % 8);
            let dj = 8 * qj + col;
            assert(0 <= dd < 16 && 0 <= dj < 16 && a0 == spec.vt_addr(dd, dj));
            assert(spec.vt_addr(dd, dj) == tc_swz_half_addr(vt_base, 16 * strip + dd, 16 * j + dj));
            let lin1 = vt_base + 128 * (16 * strip + dd) + 2 * (16 * j + dj);
            let lin2 = vt_base + 128 * d2 + 2 * j2;
            lemma_tma_swizzle_involution(SwizzleKind::Xor128B, lin1);
            lemma_tma_swizzle_involution(SwizzleKind::Xor128B, lin2);
            assert(lin1 == lin2 && 16 * strip + dd == d2 && 16 * j + dj == j2);
        }
    }
}

pub proof fn lemma_vt_valid_rows(ctx: TcCtaCtx, pre: CtaState, gw: int, rows: Seq<int>)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        cta_state_shapes(pre, ctx.n_threads()), 0 <= gw < (ctx.n_threads() / 32) as int, rows.len() == 32,
        forall|p: int| 0 <= p < 32 ==>
            spec_current_r(#[trigger] pre.threads[32 * gw + p], ctx.plan.lp.lsc@[7]) == Ok(rows[p]),
        forall|p: int| 0 <= p < 32 ==> (#[trigger] rows[p]) % 16 == 0 && ctx.arena_base() <= rows[p]
            && rows[p] + 16 <= ctx.arena_base() + ctx.geo().arena_bytes as int,
    ensures
        ({
            let ws = hopper_vt_env(ctx).warp_state(pre, gw);
            let range = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
            &&& warp_mat::valid_rows(range, ws, ctx.plan.lp.lsc@[7])
            &&& warp_mat::rows(ws, ctx.plan.lp.lsc@[7]) == rows
        }),
{
    lemma_hopper_arena_binding(ctx);
    let rid = ctx.geo().arena_region;
    let pl = ctx.place();
    let range = placement::general_binding(&ctx.l, pl, rid)->Some_0;
    assert(range.base + range.bytes <= 4294967296) by {
        let i = choose|i: int| placement::names(ctx.l.shared_regions@, rid, i);
        touch(pl.offsets[i]);
    }
    let ws = hopper_vt_env(ctx).warp_state(pre, gw);
    let reg = ctx.plan.lp.lsc@[7];
    assert(warp_mat::rows(ws, reg) =~= rows) by {
        assert forall|p: int| 0 <= p < 32 implies #[trigger] warp_mat::rows(ws, reg)[p] == rows[p] by {
            assert(ws.threads[p] == pre.threads[32 * gw + p]);
        }
    }
    assert forall|p: int| 0 <= p < 32 implies spec_current_r(ws.threads[p], reg) == Ok(#[trigger] rows[p]) by {
        assert(ws.threads[p] == pre.threads[32 * gw + p]);
    }
}

/// Every element of the selected tile is covered by the two-byte store footprint.
pub(super) proof fn lemma_vt_st_footprint(ctx: TcCtaCtx, cs: nat, strip: int, j: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, cs < ctx.geo().stages,
        0 <= strip < (ctx.geo().feat_dim / 16) as int && 0 <= j < 4,
    ensures ({
        let spec = hopper_vt_spec(ctx, cs, strip, j);
        let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
        let fp = warp_mat::footprint(r_st);
        let wb = fp.union(fp.map(|a: int| a + 1));
        forall|d: int, j2: int| 0 <= d < ctx.geo().feat_dim as int && 0 <= j2 < 64
            && d / 16 == strip && j2 / 16 == j ==> {
            let phys = #[trigger] tc_swz_half_addr(ctx.vt_base(), d, j2);
            wb.contains(phys) && wb.contains(phys + 1)
        }
    }),
{
    hide(tma_swizzle_addr);
    hide(tc_swz_half_addr);
    lemma_hopper_arena_disjoint(ctx);
    lemma_vt_row_bounds(ctx, cs, strip, j);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    let fp = warp_mat::footprint(r_st);
    let wb = fp.union(fp.map(|a: int| a + 1));
    assert forall|d: int, j2: int| 0 <= d < ctx.geo().feat_dim as int && 0 <= j2 < 64
        && d / 16 == strip && j2 / 16 == j implies {
        let phys = #[trigger] tc_swz_half_addr(ctx.vt_base(), d, j2);
        wb.contains(phys) && wb.contains(phys + 1)
    } by {
        let phys = tc_swz_half_addr(ctx.vt_base(), d, j2);
        let dd = d - 16 * strip;
        let dj = j2 - 16 * j;
        let (lane, i, h) = lemma_hopper_quad_bij(true, dj, dd);
        let (p_st, c_st) = warp_mat::matrix_coord(true, lane, i, h);
        lemma_hopper_row_cell(spec, p_st, c_st);
        touch(spec.vt_addr(dd, dj));
        assert(r_st[p_st] == spec.hopper_st_row(p_st));
        assert(warp_mat::matrix_addr(r_st, true, lane, i, h) == phys);
        assert(0 <= phys < 4294967296);
        assert(warp_mat::in_row(r_st, p_st, phys));
        assert(fp.contains(phys));
        assert(fp.map(|x: int| x + 1).contains(phys + 1));
    }
}

/// Scalar/invariant projection for warp `gw` poised at `vt_ld_pc(ctx, s_loc, j)`.
pub(super) proof fn lemma_vt_ld_proj(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int, s_loc_j: (int, int))
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < (ctx.n_threads() / 32) as int,
        0 <= s_loc_j.0 < tc_vt_spw(ctx.geo()) && 0 <= s_loc_j.1 < 4,
        tc_inv_shapes(ctx, pre, g), tc_inv_barriers(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_ld_pc(ctx, s_loc_j.0, s_loc_j.1) as nat,
    ensures
        ({
            let (s_loc, j) = s_loc_j;
            let leader = 32 * gw;
            let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
            let iter = g.vt.iter;
            let cs = tc_c_slot(ctx.geo().stages as nat, iter);
            let ep = iter / (ctx.geo().stages as nat);
            let spec = hopper_vt_spec(ctx, cs, strip, j);
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            &&& cta_state_shapes(pre, ctx.n_threads()) && iter < ctx.num_iters()
            &&& g.q_phase is Ready
            &&& g.vt.warps_done[gw] == (s_loc * 4 + j) as nat
            &&& (match g.slots[cs as int] { TcSlotPhase::Readable { ep: e, iter: i, arrived } => e == ep && i == iter && !arrived[leader], _ => false })
            &&& tma_has_acquired(acq_w, ctx.full_bar_addr(cs), ep)
            &&& (forall|l: int| 0 <= l < 32 ==> {
                let th = #[trigger] pre.threads[leader + l];
                &&& g.th[leader + l].iter == iter
                &&& pre.warp_branch_history[leader + l] == pre.warp_branch_history[leader]
                &&& spec_state_well_formed(th) && spec_state_reg_counts_match(th, &ctx.p)
                &&& spec_current_r(th, ctx.plan.lp.lsc@[7]) == Ok(spec.hopper_ld_row(l))
            })
        }),
{
    hide(tc_vt_warp_epoch_of);
    hide(tma_swizzle_addr);
    hide(tc_hopper_wg_ok);
    hide(tc_vt_loaded_tile_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    let (s_loc, j) = s_loc_j;
    let leader = 32 * gw;
    let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
    let iter = g.vt.iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    let ep = iter / (ctx.geo().stages as nat);
    lemma_vt_matrix_lines(ctx, s_loc, j);
    touch(pre.threads[leader + 0]);
    lemma_vt_active(ctx, pre, g, leader);
    lemma_hopper_vt_spec_rows(ctx, cs, strip, j);
    assert(cta_state_shapes(pre, ctx.n_threads()) && (forall|l: int| 0 <= l < 32 ==> {
        let th = #[trigger] pre.threads[leader + l];
        spec_state_well_formed(th) && spec_state_reg_counts_match(th, &ctx.p)
            && pre.warp_branch_history[leader + l] == tc_hist_of(ctx, g.th[leader + l].iter, th.pc, CollectiveScope::Warp)
    })) by {
        reveal(tc_inv_shapes);
        assert forall|l: int| 0 <= l < 32 implies spec_state_well_formed(#[trigger] pre.threads[leader + l])
            && spec_state_reg_counts_match(pre.threads[leader + l], &ctx.p)
            && pre.warp_branch_history[leader + l] == tc_hist_of(ctx, g.th[leader + l].iter, pre.threads[leader + l].pc, CollectiveScope::Warp) by {
            touch(pre.threads[leader + l]);
        }
    }
    assert(g.vt.warps_done[gw] == (s_loc * 4 + j) as nat && (forall|l: int| 0 <= l < 32 ==> {
        let th = #[trigger] pre.threads[leader + l];
        g.th[leader + l].iter == iter && spec_current_r(th, ctx.plan.lp.lsc@[7]) == Ok(hopper_vt_spec(ctx, cs, strip, j).hopper_ld_row(l))
    })) by {
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[leader + 0]);
        touch(g.vt.warps_done[gw]);
        assert(tc_vt_warp_epoch_of(ctx, vt_ld_pc(ctx, s_loc, j) as nat) == (2 * (s_loc * 4 + j)) as nat);
        assert forall|l: int| 0 <= l < 32 implies g.th[leader + l].iter == iter
            && spec_current_r(#[trigger] pre.threads[leader + l], ctx.plan.lp.lsc@[7])
                == Ok(hopper_vt_spec(ctx, cs, strip, j).hopper_ld_row(l)) by {
            touch(pre.threads[leader + l]);
            touch(vt_jtile_pc(ctx, s_loc, j));
            assert((leader + l) / 32 == gw && (leader + l) % 32 == l);
            assert(tc_vt_strip_lane_ok(ctx, pre.threads[leader + l], cs, gw, l, s_loc));
            touch(Seq::new(32, |p: int| hopper_vt_spec(ctx, cs, strip, j).hopper_ld_row(p))[l]);
        }
    }
    assert(iter < ctx.num_iters() && g.th[leader].slot_laps[cs as int] == ep + 1
        && (match g.slots[cs as int] { TcSlotPhase::Readable { iter: i, arrived, .. } => i == iter && !arrived[leader], _ => false })) by {
        reveal(tc_inv_threads);
        touch(pre.threads[leader + 0]);
        assert(tc_th_loop_ok(ctx, pre, g, leader));
    }
    assert(tma_has_acquired(pre.tma_acquired[leader], ctx.full_bar_addr(cs), ep)
        && (match g.slots[cs as int] { TcSlotPhase::Readable { ep: e, iter: i, .. } => e == ep && i == iter, _ => false })) by {
        reveal(tc_inv_barriers);
        touch(g.th[leader]);
        touch(ctx.full_bar_addr(cs));
    }
    lemma_tma_acq_join_ge(pre.tma_acquired, leader, leader + 32, leader, ctx.full_bar_addr(cs), ep);
}

} // verus!
