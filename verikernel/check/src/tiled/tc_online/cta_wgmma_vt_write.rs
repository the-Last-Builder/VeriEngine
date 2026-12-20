//! Shared memory and warpgroup invariants after a matrix store.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_ctrl::*;
use super::cta_wgmma_smem_tiles::*;
use super::cta_wgmma_spec::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_frame::*;
use super::cta_wgmma_vt_ld::*;
use super::cta_wgmma_vt_model::*;
use super::cta_wgmma_vt_st::*;
use super::cta_wgmma_vt_store_model::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use super::types::*;
use super::v_transpose_addr::*;
use super::v_transpose_hopper::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Isolated `tc_inv_smem` preservation across `StMatrixX4B16 { trans: true }` at `vt_st_pc`.
/// A write to disjoint bytes cannot affect an outstanding write permission.
proof fn lemma_vt_byte_unchanged(mid: CtaState, post: CtaState, u: int, a: int)
    requires
        post.vclock == mid.vclock && post.tma_acquired == mid.tma_acquired && post.barriers == mid.barriers,
        post.smem_last_write.get(a) == mid.smem_last_write.get(a),
        post.smem_last_reads.get(a) == mid.smem_last_reads.get(a),
        post.smem_tma_sync.get(a) == mid.smem_tma_sync.get(a),
        smem_byte_writable(mid.vclock[u], mid.tma_acquired[u], mid, a, false),
    ensures
        smem_byte_writable(post.vclock[u], post.tma_acquired[u], post, a, false),
{
    if post.smem_last_reads.dom().contains(a) {
        assert(post.smem_last_reads[a] == mid.smem_last_reads[a]);
    }
}

proof fn lemma_vt_st_cells(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    gw_sl_j: (int, int, int),
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw_sl_j.0 < (ctx.n_threads() / 32) as int,
        0 <= gw_sl_j.1 < tc_vt_spw(ctx.geo()) && 0 <= gw_sl_j.2 < 4,
        tc_inv_shapes(ctx, pre, g), tc_inv_smem(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g), g.q_phase is Ready,
        tc_inv_shapes(ctx, post, g2),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi && g2.th == g.th,
        g2.vt == (TcVtGhost { warps_done: g.vt.warps_done.update(gw_sl_j.0, (g.vt.warps_done[gw_sl_j.0] + 1) as nat), ..g.vt }),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw_sl_j.0 + l]).pc == vt_st_pc(ctx, gw_sl_j.1, gw_sl_j.2) as nat,
        hopper_vt_env(ctx).step_warp(pre, post, gw_sl_j.0, vt_st_pc(ctx, gw_sl_j.1, gw_sl_j.2) as nat),
        tc_vt_loaded_tile_ok(ctx, pre, g, gw_sl_j.0, gw_sl_j.1, gw_sl_j.2),
        !g.vt.ready && g.vt.warps_done[gw_sl_j.0] == (gw_sl_j.1 * 4 + gw_sl_j.2) as nat,
        forall|l: int| 0 <= l < 32 ==> spec_current_r(#[trigger] pre.threads[32 * gw_sl_j.0 + l], ctx.plan.lp.lsc@[7])
            == Ok(hopper_vt_spec(ctx, tc_c_slot(ctx.geo().stages as nat, g.vt.iter), tc_vt_spw(ctx.geo()) * gw_sl_j.0 + gw_sl_j.1, gw_sl_j.2).hopper_st_row(l)),
        smem_regions(ctx, CtaState {
            smem: pre.smem, smem_ideal: pre.smem_ideal, smem_last_write: pre.smem_last_write,
            smem_last_reads: pre.smem_last_reads, smem_tma_sync: pre.smem_tma_sync,
            smem_unpublished_generic: pre.smem_unpublished_generic, ..post
        }, g),
    ensures
        forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < ctx.geo().feat_dim as int && 0 <= j < 64 ==> hopper_vt_cell(ctx, post, g2, d, j),
{
    hide(tma_swizzle_addr);
    hide(smem_byte_readable);
    hide(smem_byte_writable);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_hopper_regs_disjoint(ctx);
    let (gw, s_loc, j) = gw_sl_j;
    let pc = vt_st_pc(ctx, s_loc, j) as nat;
    let leader = 32 * gw;
    let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
    let lsc = ctx.plan.lp.lsc@;
    let vals = lemma_vt_matrix_lines(ctx, s_loc, j).1;
    touch(pre.threads[leader + 0]);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    lemma_hopper_vt_spec_rows(ctx, cs, strip, j);

    assert(g.vt.warps_done.len() == ctx.n_threads() / 32 && cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads())) by { reveal(tc_inv_shapes); }
    lemma_model_stmatrix_unpack(hopper_vt_env(ctx), pre, post, (gw, pc), (vals, lsc[7], r_st));
    let tr = HopperTransposeStep { pre, mid: pre, post, pc_ld: pc, pc_st: pc, addr_ld: lsc[7], addr_st: lsc[7], regs_r4: vals };
    lemma_hopper_st_vt_tile(hopper_vt_tctx(ctx, gw), spec, tr);
    let fp = warp_mat::footprint(r_st);
    let wb = fp.union(fp.map(|a: int| a + 1));
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let mid = CtaState {
        smem: pre.smem, smem_ideal: pre.smem_ideal, smem_last_write: pre.smem_last_write,
        smem_last_reads: pre.smem_last_reads, smem_tma_sync: pre.smem_tma_sync,
        smem_unpublished_generic: pre.smem_unpublished_generic, ..post
    };
    assert forall|d: int, j2: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j2)]
        0 <= d < geo.feat_dim as int && 0 <= j2 < 64 implies hopper_vt_cell(ctx, post, g2, d, j2) by {
        let phys = tc_swz_half_addr(ctx.vt_base(), d, j2);
        assert(hopper_vt_cell(ctx, mid, g, d, j2));
        let gw2 = (d / 16) / tc_vt_spw(geo);
        let ord = ((d / 16) % tc_vt_spw(geo)) * 4 + j2 / 16;
        assert(0 <= gw2 < n / 32);
        if d / 16 == strip && j2 / 16 == j {
            let dd = d - 16 * strip;
            let dj = j2 - 16 * j;
            touch(hopper_st_cell_ok(spec, tr, gw, dj, dd));
            let (lane, i, h) = hopper_cell_slot(true, dj, dd);
            assert(0 <= i < 4 && vals[i] == lsc[i]);
            assert(gw2 == gw && ord + 1 == g2.vt.warps_done[gw2]);
            touch(spec.vt_addr(dd, dj));
            assert(spec.vt_addr(dd, dj) == phys);
            let hv = ctx.v_half((g.vt.iter as int) * 64 + j2, d);
            assert(pre.packed_regs[leader + lane].get((lsc[i].id, h)) == Some(Cut::point(Storage::Bf16.decode(hv as int))));
            assert(smem_halves(post.smem)[phys] == hv);
        } else {
            assert(!wb.contains(phys) && !wb.contains(phys + 1));
            assert(post.smem.get(phys) == mid.smem.get(phys) && post.smem.get(phys + 1) == mid.smem.get(phys + 1)
                && post.smem_ideal.get(phys) == mid.smem_ideal.get(phys)
                && post.smem_last_write.get(phys) == mid.smem_last_write.get(phys)
                && post.smem_last_write.get(phys + 1) == mid.smem_last_write.get(phys + 1)
                && post.smem_last_reads.get(phys) == mid.smem_last_reads.get(phys)
                && post.smem_last_reads.get(phys + 1) == mid.smem_last_reads.get(phys + 1)
                && post.smem_tma_sync.get(phys) == mid.smem_tma_sync.get(phys)
                && post.smem_tma_sync.get(phys + 1) == mid.smem_tma_sync.get(phys + 1)
                && post.smem_unpublished_generic.get(phys) == mid.smem_unpublished_generic.get(phys)
                && post.smem_unpublished_generic.get(phys + 1) == mid.smem_unpublished_generic.get(phys + 1));
            assert((ord < g2.vt.warps_done[gw2]) == (ord < g.vt.warps_done[gw2]));
            if ord >= g2.vt.warps_done[gw2] {
                assert forall|lane: int| 0 <= lane < 32
                    && post.threads[32 * gw2 + lane].pc >= ctx.plan.lp.vt_start_pc as nat
                    && post.threads[32 * gw2 + lane].pc < ctx.plan.lp.vt_fence_pc as nat
                    && g2.th[32 * gw2 + lane].iter == g2.vt.iter implies
                    smem_byte_writable(#[trigger] post.vclock[32 * gw2 + lane], post.tma_acquired[32 * gw2 + lane], post, phys, false)
                    && smem_byte_writable(post.vclock[32 * gw2 + lane], post.tma_acquired[32 * gw2 + lane], post, phys + 1, false) by {
                    let u = 32 * gw2 + lane;
                    touch(mid.vclock[u]);
                    lemma_vt_byte_unchanged(mid, post, u, phys);
                    lemma_vt_byte_unchanged(mid, post, u, phys + 1);
                }
            }
        }
    }
}

pub(super) proof fn lemma_vt_st_smem_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    gw_sl_j: (int, int, int),
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw_sl_j.0 < (ctx.n_threads() / 32) as int,
        0 <= gw_sl_j.1 < tc_vt_spw(ctx.geo()) && 0 <= gw_sl_j.2 < 4,
        tc_inv_shapes(ctx, pre, g), tc_inv_smem(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g), g.q_phase is Ready,
        tc_inv_shapes(ctx, post, g2),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi && g2.th == g.th,
        g2.vt == (TcVtGhost { warps_done: g.vt.warps_done.update(gw_sl_j.0, (g.vt.warps_done[gw_sl_j.0] + 1) as nat), ..g.vt }),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw_sl_j.0 + l]).pc == vt_st_pc(ctx, gw_sl_j.1, gw_sl_j.2) as nat,
        hopper_vt_env(ctx).step_warp(pre, post, gw_sl_j.0, vt_st_pc(ctx, gw_sl_j.1, gw_sl_j.2) as nat),
        tc_vt_loaded_tile_ok(ctx, pre, g, gw_sl_j.0, gw_sl_j.1, gw_sl_j.2),
        !g.vt.ready && g.vt.warps_done[gw_sl_j.0] == (gw_sl_j.1 * 4 + gw_sl_j.2) as nat,
        forall|l: int| 0 <= l < 32 ==> spec_current_r(#[trigger] pre.threads[32 * gw_sl_j.0 + l], ctx.plan.lp.lsc@[7])
            == Ok(hopper_vt_spec(ctx, tc_c_slot(ctx.geo().stages as nat, g.vt.iter), tc_vt_spw(ctx.geo()) * gw_sl_j.0 + gw_sl_j.1, gw_sl_j.2).hopper_st_row(l)),
    ensures
        tc_inv_smem(ctx, post, g2),
{
    hide(tma_swizzle_addr);
    hide(smem_byte_readable);
    hide(smem_byte_writable);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_hopper_regs_disjoint(ctx);
    let (gw, s_loc, j) = gw_sl_j;
    let pc = vt_st_pc(ctx, s_loc, j) as nat;
    let leader = 32 * gw;
    let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
    let lsc = ctx.plan.lp.lsc@;
    let vals = lemma_vt_matrix_lines(ctx, s_loc, j).1;
    touch(pre.threads[leader + 0]);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    lemma_hopper_vt_spec_rows(ctx, cs, strip, j);

    assert(g.vt.warps_done.len() == ctx.n_threads() / 32 && cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads())) by { reveal(tc_inv_shapes); }
    lemma_model_stmatrix_unpack(hopper_vt_env(ctx), pre, post, (gw, pc), (vals, lsc[7], r_st));
    let fp = warp_mat::footprint(r_st);
    let wb = fp.union(fp.map(|a: int| a + 1));
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let mid = CtaState {
        smem: pre.smem, smem_ideal: pre.smem_ideal, smem_last_write: pre.smem_last_write,
        smem_last_reads: pre.smem_last_reads, smem_tma_sync: pre.smem_tma_sync,
        smem_unpublished_generic: pre.smem_unpublished_generic, ..post
    };
    assert forall|t: int| 0 <= t < n implies
        ((#[trigger] mid.threads[t]).pc > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[t].pc > ctx.plan.lp.vt_bar_post_pc as nat)
        && ((ctx.plan.lp.vt_start_pc as nat <= mid.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)
            ==> (ctx.plan.lp.vt_start_pc as nat <= pre.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)) by {
        touch(post.threads[t]);
        if leader <= t < leader + 32 { touch(pre.threads[leader + (t - leader)]); }
    }
    lemma_hopper_vclock_mono_smem(ctx, pre, mid, g);
    lemma_smem_parts(ctx, mid, g);
    lemma_smem_parts(ctx, post, g2);
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] post.vclock[leader + l])[leader] ==
        vclock_join_range(pre.vclock, leader, leader + 32, n)[leader] + 1 && leader < post.vclock[leader + l].len() by {
        touch(pre.threads[leader + l]);
    }
    lemma_store_owners(r_st, post, leader, vclock_join_range(pre.vclock, leader, leader + 32, n)[leader] + 1);
    reveal(spec_smem_write_observed);
    assert forall|a: int| #[trigger] post.smem.dom().contains(a) implies
        ctx.arena_base() <= a < ctx.arena_base() + (geo.arena_bytes as int) by {
        if !wb.contains(a) { assert(post.smem.get(a) == pre.smem.get(a)); }
    }
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        0 <= o < n && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o, a)
    } by {
        if !wb.contains(a) {
            touch(post.smem.get(a));
            assert(post.smem_unpublished_generic.get(a) == mid.smem_unpublished_generic.get(a)
                && post.smem_last_write.get(a) == mid.smem_last_write.get(a));
            assert(mid.smem_unpublished_generic.dom().contains(a));
        } else {
            assert(leader <= post.smem_unpublished_generic[a] < leader + 32);
        }
    }
    assert forall|a: int| a < ctx.vt_base() implies
        post.smem.get(a) == mid.smem.get(a) && post.smem_ideal.get(a) == mid.smem_ideal.get(a)
        && post.smem_last_write.get(a) == mid.smem_last_write.get(a)
        && post.smem_last_reads.get(a) == mid.smem_last_reads.get(a)
        && post.smem_tma_sync.get(a) == mid.smem_tma_sync.get(a)
        && post.smem_unpublished_generic.get(a) == mid.smem_unpublished_generic.get(a) by {
        assert(!wb.contains(a));
    }
    lemma_vt_input_tiles(ctx, mid, post, g);
    lemma_vt_st_cells(ctx, pre, post, g, g2, gw_sl_j);
}

proof fn lemma_vt_store_cells_visible(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    s_loc_j: (int, int),
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < (ctx.n_threads() / 32) as int,
        0 <= s_loc_j.0 < tc_vt_spw(ctx.geo()) && 0 <= s_loc_j.1 < 4,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_st_pc(ctx, s_loc_j.0, s_loc_j.1) as nat,
        cta_state_shapes(post, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, gw, vt_st_pc(ctx, s_loc_j.0, s_loc_j.1) as nat),
    ensures
        g2 == (TcCtaGhost { vt: TcVtGhost { warps_done: g.vt.warps_done.update(gw, (g.vt.warps_done[gw] + 1) as nat), ..g.vt }, ..g }),
        forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < ctx.geo().feat_dim as int && 0 <= j < 64 ==> vt_unpub_cell_ok(ctx, post, g2, d, j),
{
    hide(tc_vt_warp_epoch_of);
    hide(tc_vt_strip_lane_ok);
    hide(tma_swizzle_addr);
    hide(tc_swz_half_addr);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_vt_st_proj(ctx, pre, g, gw, s_loc_j);
    let (s_loc, j) = s_loc_j;
    let pc = vt_st_pc(ctx, s_loc, j) as nat;
    let leader = 32 * gw;
    let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
    let lsc = ctx.plan.lp.lsc@;
    let vals = lemma_vt_matrix_lines(ctx, s_loc, j).1;
    touch(pre.threads[leader + 0]);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    lemma_hopper_vt_spec_rows(ctx, cs, strip, j);
    super::cta_wgmma_vt_rows::lemma_vt_st_footprint(ctx, cs, strip, j);

    lemma_model_stmatrix_unpack(hopper_vt_env(ctx), pre, post, (gw, pc), (vals, lsc[7], r_st));
    let g2 = TcCtaGhost {
        vt: TcVtGhost { warps_done: g.vt.warps_done.update(gw, (g.vt.warps_done[gw] + 1) as nat), ..g.vt },
        ..g
    };
    let n = ctx.n_threads();
    lemma_vt_active(ctx, pre, g, leader);
    touch(post.threads[leader + 0]);

    touch(pre.threads[0]);
    lemma_hopper_arena_disjoint(ctx);
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] post.vclock[leader + l])[leader] ==
        vclock_join_range(pre.vclock, leader, leader + 32, n)[leader] + 1 && leader < post.vclock[leader + l].len() by {
        touch(pre.threads[leader + l]);
    }
    lemma_store_owners(r_st, post, leader, vclock_join_range(pre.vclock, leader, leader + 32, n)[leader] + 1);
    let fp = warp_mat::footprint(r_st);
    let wb = fp.union(fp.map(|a: int| a + 1));
    assert forall|d: int, j2: int|
        0 <= d < ctx.geo().feat_dim as int && 0 <= j2 < 64 implies {
            let phys = #[trigger] tc_swz_half_addr(ctx.vt_base(), d, j2);
            if d / 16 == tc_vt_spw(ctx.geo()) * gw + s_loc && j2 / 16 == j {
                forall|l: int| 0 <= l < 32 ==> #[trigger] spec_smem_write_observed(post, 32 * gw + l, phys)
                    && #[trigger] spec_smem_write_observed(post, 32 * gw + l, phys + 1)
            } else {
                &&& post.smem_last_write.get(phys) == pre.smem_last_write.get(phys)
                &&& post.smem_last_write.get(phys + 1) == pre.smem_last_write.get(phys + 1)
                &&& post.smem_unpublished_generic.get(phys) == pre.smem_unpublished_generic.get(phys)
                &&& post.smem_unpublished_generic.get(phys + 1) == pre.smem_unpublished_generic.get(phys + 1)
            }
        } by {
        let phys = tc_swz_half_addr(ctx.vt_base(), d, j2);
        if d / 16 == strip && j2 / 16 == j {
            assert(wb.contains(phys) && wb.contains(phys + 1));
        } else {
            assert(!wb.contains(phys) && !wb.contains(phys + 1));
            touch(post.smem.get(phys));
            touch(post.smem.get(phys + 1));
        }
    }
    assert forall|l: int| 0 <= l < 32 implies !#[trigger] g.vt.fenced[leader + l] by { touch(pre.threads[leader + l]); }
    lemma_vt_tile_publication(ctx, pre, post, g, g2, (gw, s_loc, j));
    g2
}

pub(super) proof fn lemma_vt_st_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    s_loc_j: (int, int),
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < (ctx.n_threads() / 32) as int,
        0 <= s_loc_j.0 < tc_vt_spw(ctx.geo()) && 0 <= s_loc_j.1 < 4,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_st_pc(ctx, s_loc_j.0, s_loc_j.1) as nat,
        cta_state_shapes(post, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, gw, vt_st_pc(ctx, s_loc_j.0, s_loc_j.1) as nat),
    ensures
        g2 == (TcCtaGhost { vt: TcVtGhost { warps_done: g.vt.warps_done.update(gw, (g.vt.warps_done[gw] + 1) as nat), ..g.vt }, ..g }),
        tc_wgmma_local_inv(ctx, post, g2),
{
    hide(tc_vt_warp_epoch_of);
    hide(tc_vt_strip_lane_ok);
    hide(tma_swizzle_addr);
    hide(tc_hopper_wg_ok);
    hide(tc_swz_half_addr);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_vt_st_proj(ctx, pre, g, gw, s_loc_j);
    let (s_loc, j) = s_loc_j;
    let pc = vt_st_pc(ctx, s_loc, j) as nat;
    let leader = 32 * gw;
    let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
    let lsc = ctx.plan.lp.lsc@;
    let vals = lemma_vt_matrix_lines(ctx, s_loc, j).1;
    touch(pre.threads[leader + 0]);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    lemma_hopper_vt_spec_rows(ctx, cs, strip, j);

    lemma_model_stmatrix_unpack(hopper_vt_env(ctx), pre, post, (gw, pc), (vals, lsc[7], r_st));
    let g2 = TcCtaGhost {
        vt: TcVtGhost { warps_done: g.vt.warps_done.update(gw, (g.vt.warps_done[gw] + 1) as nat), ..g.vt },
        ..g
    };
    let n = ctx.n_threads();
    lemma_vt_active(ctx, pre, g, leader);
    touch(post.threads[leader + 0]);
    reveal(spec_smem_write_observed);
    reveal(tc_wgmma_local_inv);
    lemma_vt_store_cells_visible(ctx, pre, post, g, gw, s_loc_j);
    let fp = warp_mat::footprint(r_st);
    let wb = fp.union(fp.map(|a: int| a + 1));
    assert(tc_hopper_global_ok(ctx, post, g2)) by {
        assert(post.vclock[leader][leader] == vclock_join_range(pre.vclock, leader, leader + 32, n)[leader] + 1);
        assert forall|a: int| #[trigger] post.smem_last_write.dom().contains(a) implies {
            let (w, clk) = post.smem_last_write[a];
            (w as int) < n && clk <= post.vclock[w as int][w as int]
        } by {
            if !wb.contains(a) { touch(post.smem.get(a)); assert(post.smem_last_write.get(a) == pre.smem_last_write.get(a)); }
        }
        assert forall|a: int, r: nat| #[trigger] post.smem_last_reads.dom().contains(a)
            && #[trigger] post.smem_last_reads[a].dom().contains(r) implies
            (r as int) < n && post.smem_last_reads[a][r] <= post.vclock[r as int][r as int] by {
            touch(post.smem.get(a));
            assert(!wb.contains(a) && post.smem_last_reads.get(a) == pre.smem_last_reads.get(a));
        }
        assert forall|a: int| ctx.vt_base() <= a < ctx.vt_base() + (ctx.geo().feat_dim as int) * 128 implies
            !#[trigger] post.smem_tma_sync.dom().contains(a) by {
            if !wb.contains(a) { touch(post.smem.get(a)); assert(post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)); }
        }
        assert(ctx.plan.lp.vt_start_pc as nat <= post.threads[leader].pc <= ctx.plan.lp.wgmma_wait_s2_pc as nat);
    }
    assert(vals[0] == lsc[0] && vals[1] == lsc[1] && vals[2] == lsc[2] && vals[3] == lsc[3]);
    assert(g.vt.warps_done.len() == n / 32 && g.vt.fenced.len() == n) by { reveal(tc_inv_shapes); }
    lemma_vt_matrix_local(ctx, pre, post, g, g2, (gw, s_loc, j, true));
    lemma_vt_wg_frame(ctx, pre, post, g, g2);
    g2
}

} // verus!
