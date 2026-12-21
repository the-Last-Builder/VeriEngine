//! Shared-memory access for a matrix load.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_rows::*;
use super::plan_types::*;
use super::v_transpose_addr::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_vt_load_access(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    s_loc_j: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < (ctx.n_threads() / 32) as int,
        0 <= s_loc_j.0 < tc_vt_spw(ctx.geo()) && 0 <= s_loc_j.1 < 4,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_ld_pc(
                ctx,
                s_loc_j.0,
                s_loc_j.1,
            ) as nat,
    ensures
        ({
            let (s_loc, j) = s_loc_j;
            let leader = 32 * gw;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
            let spec = hopper_vt_spec(ctx, cs, tc_vt_spw(ctx.geo()) * gw + s_loc, j);
            let r_ld = Seq::new(32, |p: int| spec.hopper_ld_row(p));
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, ctx.n_threads());
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            &&& (forall|p: int|
                0 <= p < 32 ==> smem_free_of_pending_loads(
                    pre.pending_loads,
                    #[trigger] r_ld[p],
                    16,
                ) && (forall|a: int|
                    r_ld[p] <= a < r_ld[p] + 16 ==> #[trigger] smem_byte_readable(
                        vc_w,
                        acq_w,
                        pre,
                        a,
                        false,
                    )))
            &&& (forall|p: int, c: int|
                0 <= p < 32 && 0 <= c < 8 ==> {
                    let ma = #[trigger] (r_ld[p] + 2 * c);
                    smem_halves(pre.smem).dom().contains(ma) && smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        ma,
                    ) is Some
                })
        }),
{
    hide(tma_swizzle_addr);
    hide(tc_q_tile_ok);
    hide(tc_smem_fresh);
    hide(tc_slot_empty_byte_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(smem_byte_writable);
    hide(tc_pending_wgmma_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_vt_ld_proj(ctx, pre, g, gw, s_loc_j);
    let (s_loc, j) = s_loc_j;
    let pc = vt_ld_pc(ctx, s_loc, j) as nat;
    let leader = 32 * gw;
    let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
    let dh = strip / 4;
    let iter = g.vt.iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    let ep = iter / (ctx.geo().stages as nat);
    let lsc = ctx.plan.lp.lsc@;
    lemma_vt_matrix_lines(ctx, s_loc, j).0;
    touch(pre.threads[leader + 0]);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_ld = Seq::new(32, |p: int| spec.hopper_ld_row(p));
    lemma_hopper_vt_spec_rows(ctx, cs, strip, j);

    touch(ctx.k_slot_addr(cs, dh));
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, ctx.n_threads());
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    assert(tc_kv_tile_ok(ctx, pre, cs, dh, true, iter, ep)) by {
        reveal(tc_inv_smem);
        touch(g.slots[cs as int]);
        touch(tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, ep));
    }
    assert forall|p: int| 0 <= p < 32 implies smem_free_of_pending_loads(
        pre.pending_loads,
        #[trigger] r_ld[p],
        16,
    ) && (forall|a: int|
        r_ld[p] <= a < r_ld[p] + 16 ==> #[trigger] smem_byte_readable(
            vc_w,
            acq_w,
            pre,
            a,
            false,
        )) by {
        assert forall|i: int| 0 <= i < pre.pending_loads.len() implies !spans_overlap(
            (#[trigger] pre.pending_loads[i]).smem_addr,
            pre.pending_loads[i].total_bytes,
            r_ld[p],
            16,
        ) by {
            reveal(tc_inv_pending);
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
            assert forall|si: nat, h: int|
                #![trigger ctx.v_slot_addr(si, h)]
                #![trigger ctx.k_slot_addr(si, h)]
                si < ctx.geo().stages && si != cs && 0 <= h
                    < ctx.geo().d_halves as int implies !spans_overlap(
                ctx.k_slot_addr(si, h),
                8192,
                r_ld[p],
                16,
            ) && !spans_overlap(ctx.v_slot_addr(si, h), 8192, r_ld[p], 16) by {
                touch(ctx.k_slot_addr(si, h));
                touch(ctx.k_slot_addr(si, 0));
            }
        }
        assert forall|a: int| r_ld[p] <= a < r_ld[p] + 16 implies #[trigger] smem_byte_readable(
            vc_w,
            acq_w,
            pre,
            a,
            false,
        ) by {
            assert(pre.smem.dom().contains(a));
        }
    }
    assert forall|p: int, c: int| 0 <= p < 32 && 0 <= c < 8 implies {
        let ma = #[trigger] (r_ld[p] + 2 * c);
        smem_halves(pre.smem).dom().contains(ma) && smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            ma,
        ) is Some
    } by {
        lemma_hopper_row_cell(spec, p, c);
        let (qj, qd) = spec.quad_jd(p / 8);
        let dj = 8 * qj + (p % 8);
        let dd = 8 * qd + c;
        touch(spec.v_addr(dj, dd));
        touch(
            tc_swz_half_addr(
                tc_kv_tile_base(ctx, cs, dh, true),
                16 * j + dj,
                16 * (strip % 4) + dd,
            ),
        );
    }
}

} // verus!
