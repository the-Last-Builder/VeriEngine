//! Conflict freedom and access conditions for a matrix store.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_ld::*;
use super::cta_wgmma_vt_st::*;
use super::plan_types::*;
use super::v_transpose_addr::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_vt_store_no_conflicts(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, addr: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_pending(ctx, pre, g),
        g.q_phase is Ready,
        !g.vt.ready,
        ctx.vt_base() <= addr && addr + 16 <= ctx.vt_base() + ctx.geo().feat_dim * 128,
    ensures
        smem_free_of_pending_loads(pre.pending_loads, addr, 16),
        smem_free_of_unread_stores(pre.pending_stores, addr, 16),
        smem_free_of_pending_wgmma(pre.pending_wgmmas, addr, 16),
{
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_arena_disjoint(ctx);
    assert(smem_free_of_pending_loads(pre.pending_loads, addr, 16) && smem_free_of_unread_stores(
        pre.pending_stores,
        addr,
        16,
    ) && smem_free_of_pending_wgmma(pre.pending_wgmmas, addr, 16)) by {
        reveal(tc_inv_pending);
        assert forall|i: int| 0 <= i < pre.pending_loads.len() implies !spans_overlap(
            (#[trigger] pre.pending_loads[i]).smem_addr,
            pre.pending_loads[i].total_bytes,
            addr,
            16,
        ) by {
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
        }
        assert forall|i: int| 0 <= i < pre.pending_stores.len() implies !spans_overlap(
            (#[trigger] pre.pending_stores[i]).smem_addr,
            pre.pending_stores[i].total_bytes,
            addr,
            16,
        ) by {
            touch(pre.pending_stores[i]);
        }
        assert forall|i: int|
            #![trigger pre.pending_wgmmas[i]]
            0 <= i < pre.pending_wgmmas.len() implies forall|r: int| #[trigger]
            pre.pending_wgmmas[i].smem_rows.contains(r) ==> !spans_overlap(r, 16, addr, 16) by {
            let pw = pre.pending_wgmmas[i];
            assert(tc_pending_wgmma_ok(ctx, g, pw) && pw.d_reg_ids == regf32_seq_set(
                ctx.plan.lp.s_regs@,
            ));
            let cs2 = choose|cs2: nat|
                cs2 < ctx.geo().stages && g.slots[cs2 as int] is Readable && (forall|r: int|
                 #[trigger]
                    pw.smem_rows.contains(r) ==> (ctx.q_wg_smem_base(pw.warpgroup as int) <= r && r
                        + 16 <= ctx.q_wg_smem_base(pw.warpgroup as int) + (
                    ctx.geo().q_wg_bytes as int)) || (ctx.k_slot_addr(cs2, 0) <= r && r + 16
                        <= ctx.k_slot_addr(cs2, 0) + (ctx.geo().kv_tile_bytes as int)));
            touch(ctx.k_slot_addr(cs2, 0));
            touch(ctx.q_tile_addr(pw.warpgroup as int, 0));
            touch(ctx.q_tile_addr(pw.warpgroup as int, 1));
        }
    }
}

pub(super) proof fn lemma_vt_store_access(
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
            0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_st_pc(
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
            let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, ctx.n_threads());
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            forall|p: int|
                0 <= p < 32 ==> smem_free_of_pending_loads(
                    pre.pending_loads,
                    #[trigger] r_st[p],
                    16,
                ) && smem_free_of_unread_stores(pre.pending_stores, r_st[p], 16)
                    && smem_free_of_pending_wgmma(pre.pending_wgmmas, r_st[p], 16) && (forall|
                    a: int,
                |
                    r_st[p] <= a < r_st[p] + 16 ==> #[trigger] smem_byte_writable(
                        vc_w,
                        acq_w,
                        pre,
                        a,
                        false,
                    ))
        }),
{
    hide(tma_swizzle_addr);
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_smem_fresh);
    hide(tc_slot_empty_byte_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(smem_byte_readable);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_vt_st_proj(ctx, pre, g, gw, s_loc_j);
    let (s_loc, j) = s_loc_j;
    let pc = vt_st_pc(ctx, s_loc, j) as nat;
    let leader = 32 * gw;
    let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
    let lsc = ctx.plan.lp.lsc@;
    lemma_vt_matrix_lines(ctx, s_loc, j).1;
    touch(pre.threads[leader + 0]);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    lemma_hopper_vt_spec_rows(ctx, cs, strip, j);

    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, ctx.n_threads(), leader, leader);
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, ctx.n_threads());
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    assert forall|p: int| 0 <= p < 32 implies smem_free_of_pending_loads(
        pre.pending_loads,
        #[trigger] r_st[p],
        16,
    ) && smem_free_of_unread_stores(pre.pending_stores, r_st[p], 16) && smem_free_of_pending_wgmma(
        pre.pending_wgmmas,
        r_st[p],
        16,
    ) && (forall|a: int|
        r_st[p] <= a < r_st[p] + 16 ==> #[trigger] smem_byte_writable(
            vc_w,
            acq_w,
            pre,
            a,
            false,
        )) by {
        lemma_vt_store_no_conflicts(ctx, pre, g, r_st[p]);
        assert forall|a: int| r_st[p] <= a < r_st[p] + 16 implies #[trigger] smem_byte_writable(
            vc_w,
            acq_w,
            pre,
            a,
            false,
        ) by {
            let col = (a - r_st[p]) / 2;
            let a0 = r_st[p] + 2 * col;
            assert(0 <= col < 8 && (a == a0 || a == a0 + 1));
            lemma_hopper_row_cell(spec, p, col);
            let (qj, qd) = spec.quad_jd(p / 8);
            let dd = 8 * qd + (p % 8);
            let dj = 8 * qj + col;
            touch(spec.vt_addr(dd, dj));
            assert(a0 == tc_swz_half_addr(ctx.vt_base(), 16 * strip + dd, 16 * j + dj));
            assert(smem_byte_writable(pre.vclock[leader], pre.tma_acquired[leader], pre, a, false))
                by {
                reveal(tc_inv_smem);
                touch(tc_swz_half_addr(ctx.vt_base(), 16 * strip + dd, 16 * j + dj));
                touch(pre.vclock[leader + 0]);
                touch(pre.threads[leader + 0]);
                assert((16 * strip + dd) / 16 == strip && (16 * j + dj) / 16 == j);
            }
            assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] vc_w[u])
                >= pre.vclock[leader][u] by {
                lemma_vclock_join_ge_wf(
                    pre.vclock,
                    leader,
                    leader + 32,
                    ctx.n_threads(),
                    leader,
                    u,
                );
            }
            if pre.smem_tma_sync.dom().contains(a) {
                lemma_tma_acq_join_dom_ge(
                    pre.tma_acquired,
                    leader,
                    leader + 32,
                    leader,
                    pre.smem_tma_sync[a].0,
                );
            }
            if pre.smem_last_reads.dom().contains(a) {
                assert forall|r: nat| #[trigger] pre.smem_last_reads[a].dom().contains(r) implies (
                r as int) < vc_w.len() && vc_w[r as int] >= pre.smem_last_reads[a][r] by {
                    assert(vc_w[r as int] >= pre.vclock[leader][r as int]);
                }
            }
        }
    }
}

} // verus!
