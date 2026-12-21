//! Preserve unwritten bytes and update stored transpose cells.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_ld::*;
use super::cta_wgmma_vt_model::*;
use super::cta_wgmma_vt_store_model::*;
use super::plan_types::*;
use super::v_transpose_hopper::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Isolated `tc_inv_smem` preservation across `StMatrixX4B16 { trans: true }` at `vt_st_pc`.
/// A write to disjoint bytes cannot affect an outstanding write permission.
proof fn lemma_vt_byte_unchanged(mid: CtaState, post: CtaState, u: int, a: int)
    requires
        post.vclock == mid.vclock && post.tma_acquired == mid.tma_acquired && post.barriers
            == mid.barriers,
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

pub(super) proof fn lemma_vt_st_cells(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    gw_sl_j: (int, int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw_sl_j.0 < (ctx.n_threads() / 32) as int,
        0 <= gw_sl_j.1 < tc_vt_spw(ctx.geo()) && 0 <= gw_sl_j.2 < 4,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_smem(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        g.q_phase is Ready,
        tc_inv_shapes(ctx, post, g2),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi && g2.th == g.th,
        g2.vt == (TcVtGhost {
            warps_done: g.vt.warps_done.update(gw_sl_j.0, (g.vt.warps_done[gw_sl_j.0] + 1) as nat),
            ..g.vt
        }),
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw_sl_j.0 + l]).pc == vt_st_pc(
                ctx,
                gw_sl_j.1,
                gw_sl_j.2,
            ) as nat,
        hopper_vt_env(ctx).step_warp(
            pre,
            post,
            gw_sl_j.0,
            vt_st_pc(ctx, gw_sl_j.1, gw_sl_j.2) as nat,
        ),
        tc_vt_loaded_tile_ok(ctx, pre, g, gw_sl_j.0, gw_sl_j.1, gw_sl_j.2),
        !g.vt.ready && g.vt.warps_done[gw_sl_j.0] == (gw_sl_j.1 * 4 + gw_sl_j.2) as nat,
        forall|l: int|
            0 <= l < 32 ==> spec_current_r(
                #[trigger] pre.threads[32 * gw_sl_j.0 + l],
                ctx.plan.lp.lsc@[7],
            ) == Ok(
                hopper_vt_spec(
                    ctx,
                    tc_c_slot(ctx.geo().stages as nat, g.vt.iter),
                    tc_vt_spw(ctx.geo()) * gw_sl_j.0 + gw_sl_j.1,
                    gw_sl_j.2,
                ).hopper_st_row(l),
            ),
        smem_regions(
            ctx,
            CtaState {
                smem: pre.smem,
                smem_ideal: pre.smem_ideal,
                smem_last_write: pre.smem_last_write,
                smem_last_reads: pre.smem_last_reads,
                smem_tma_sync: pre.smem_tma_sync,
                smem_unpublished_generic: pre.smem_unpublished_generic,
                ..post
            },
            g,
        ),
    ensures
        forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < ctx.geo().feat_dim as int && 0 <= j < 64 ==> hopper_vt_cell(
                ctx,
                post,
                g2,
                d,
                j,
            ),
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

    assert(g.vt.warps_done.len() == ctx.n_threads() / 32 && cta_state_shapes(pre, ctx.n_threads())
        && cta_state_shapes(post, ctx.n_threads())) by {
        reveal(tc_inv_shapes);
    }
    lemma_model_stmatrix_unpack(hopper_vt_env(ctx), pre, post, (gw, pc), (vals, lsc[7], r_st));
    let tr = HopperTransposeStep {
        pre,
        mid: pre,
        post,
        pc_ld: pc,
        pc_st: pc,
        addr_ld: lsc[7],
        addr_st: lsc[7],
        regs_r4: vals,
    };
    lemma_hopper_st_vt_tile(hopper_vt_tctx(ctx, gw), spec, tr);
    let fp = warp_mat::footprint(r_st);
    let wb = fp.union(fp.map(|a: int| a + 1));
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let mid = CtaState {
        smem: pre.smem,
        smem_ideal: pre.smem_ideal,
        smem_last_write: pre.smem_last_write,
        smem_last_reads: pre.smem_last_reads,
        smem_tma_sync: pre.smem_tma_sync,
        smem_unpublished_generic: pre.smem_unpublished_generic,
        ..post
    };
    assert forall|d: int, j2: int|
        #![trigger tc_swz_half_addr(ctx.vt_base(), d, j2)]
        0 <= d < geo.feat_dim as int && 0 <= j2 < 64 implies hopper_vt_cell(
        ctx,
        post,
        g2,
        d,
        j2,
    ) by {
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
            assert(pre.packed_regs[leader + lane].get((lsc[i].id, h)) == Some(
                Cut::point(Storage::Bf16.decode(hv as int)),
            ));
            assert(smem_halves(post.smem)[phys] == hv);
        } else {
            assert(!wb.contains(phys) && !wb.contains(phys + 1));
            assert(post.smem.get(phys) == mid.smem.get(phys) && post.smem.get(phys + 1)
                == mid.smem.get(phys + 1) && post.smem_ideal.get(phys) == mid.smem_ideal.get(phys)
                && post.smem_last_write.get(phys) == mid.smem_last_write.get(phys)
                && post.smem_last_write.get(phys + 1) == mid.smem_last_write.get(phys + 1)
                && post.smem_last_reads.get(phys) == mid.smem_last_reads.get(phys)
                && post.smem_last_reads.get(phys + 1) == mid.smem_last_reads.get(phys + 1)
                && post.smem_tma_sync.get(phys) == mid.smem_tma_sync.get(phys)
                && post.smem_tma_sync.get(phys + 1) == mid.smem_tma_sync.get(phys + 1)
                && post.smem_unpublished_generic.get(phys) == mid.smem_unpublished_generic.get(phys)
                && post.smem_unpublished_generic.get(phys + 1) == mid.smem_unpublished_generic.get(
                phys + 1,
            ));
            assert((ord < g2.vt.warps_done[gw2]) == (ord < g.vt.warps_done[gw2]));
            if ord >= g2.vt.warps_done[gw2] {
                assert forall|lane: int|
                    0 <= lane < 32 && post.threads[32 * gw2 + lane].pc
                        >= ctx.plan.lp.vt_start_pc as nat && post.threads[32 * gw2 + lane].pc
                        < ctx.plan.lp.vt_fence_pc as nat && g2.th[32 * gw2 + lane].iter
                        == g2.vt.iter implies smem_byte_writable(
                    #[trigger] post.vclock[32 * gw2 + lane],
                    post.tma_acquired[32 * gw2 + lane],
                    post,
                    phys,
                    false,
                ) && smem_byte_writable(
                    post.vclock[32 * gw2 + lane],
                    post.tma_acquired[32 * gw2 + lane],
                    post,
                    phys + 1,
                    false,
                ) by {
                    let u = 32 * gw2 + lane;
                    touch(mid.vclock[u]);
                    lemma_vt_byte_unchanged(mid, post, u, phys);
                    lemma_vt_byte_unchanged(mid, post, u, phys + 1);
                }
            }
        }
    }
}

} // verus!
