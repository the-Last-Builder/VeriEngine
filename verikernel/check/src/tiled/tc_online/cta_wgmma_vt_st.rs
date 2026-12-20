//! Hopper (`TcBackend::Wgmma`) cooperative `V -> V_T` `StMatrixX4B16 { trans: true }`
//! safety and inductive preservation proofs (`vt_st_pc`).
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
use super::cta_wgmma_vt_write::*;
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

/// Scalar/invariant projection for warp `gw` poised at `vt_st_pc(ctx, s_loc, j)`.
pub(super) proof fn lemma_vt_st_proj(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int, s_loc_j: (int, int))
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < (ctx.n_threads() / 32) as int,
        0 <= s_loc_j.0 < tc_vt_spw(ctx.geo()) && 0 <= s_loc_j.1 < 4,
        tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_st_pc(ctx, s_loc_j.0, s_loc_j.1) as nat,
    ensures
        ({
            let (s_loc, j) = s_loc_j;
            let leader = 32 * gw;
            let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
            let iter = g.vt.iter;
            let cs = tc_c_slot(ctx.geo().stages as nat, iter);
            let spec = hopper_vt_spec(ctx, cs, strip, j);
            &&& cta_state_shapes(pre, ctx.n_threads()) && iter < ctx.num_iters()
            &&& !g.vt.ready && g.q_phase is Ready
            &&& g.vt.warps_done[gw] == (s_loc * 4 + j) as nat
            &&& tc_vt_loaded_tile_ok(ctx, pre, g, gw, s_loc, j)
            &&& (forall|l: int| 0 <= l < 32 ==> {
                let th = #[trigger] pre.threads[leader + l];
                &&& g.th[leader + l].iter == iter && !g.vt.fenced[leader + l]
                &&& pre.warp_branch_history[leader + l] == pre.warp_branch_history[leader]
                &&& spec_state_well_formed(th) && spec_state_reg_counts_match(th, &ctx.p)
                &&& spec_current_r(th, ctx.plan.lp.lsc@[7]) == Ok(spec.hopper_st_row(l))
            })
        }),
{
    hide(tc_vt_warp_epoch_of);
    hide(tma_swizzle_addr);
    hide(tc_vt_loaded_tile_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let (s_loc, j) = s_loc_j;
    let leader = 32 * gw;
    let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
    let iter = g.vt.iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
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
    assert(!g.vt.ready && g.q_phase is Ready && g.vt.warps_done[gw] == (s_loc * 4 + j) as nat
        && tc_vt_loaded_tile_ok(ctx, pre, g, gw, s_loc, j)
        && (forall|l: int| 0 <= l < 32 ==> {
            let th = #[trigger] pre.threads[leader + l];
            g.th[leader + l].iter == iter && !g.vt.fenced[leader + l]
                && spec_current_r(th, ctx.plan.lp.lsc@[7]) == Ok(hopper_vt_spec(ctx, cs, strip, j).hopper_st_row(l))
        })) by {
        touch(pre.threads[leader + 0]);
        touch(g.vt.warps_done[gw]);
        assert(tc_vt_warp_epoch_of(ctx, vt_st_pc(ctx, s_loc, j) as nat) == (2 * (s_loc * 4 + j) + 1) as nat);
        assert forall|l: int| 0 <= l < 32 implies g.th[leader + l].iter == iter && !g.vt.fenced[leader + l]
            && spec_current_r(#[trigger] pre.threads[leader + l], ctx.plan.lp.lsc@[7])
                == Ok(hopper_vt_spec(ctx, cs, strip, j).hopper_st_row(l)) by {
            touch(pre.threads[leader + l]);
            touch(vt_jtile_pc(ctx, s_loc, j));
            assert((leader + l) / 32 == gw && (leader + l) % 32 == l);
            assert(tc_vt_strip_lane_ok(ctx, pre.threads[leader + l], cs, gw, l, s_loc));
            touch(Seq::new(32, |p: int| hopper_vt_spec(ctx, cs, strip, j).hopper_st_row(p))[l]);
        }
    }
}

proof fn lemma_vt_store_no_conflicts(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, addr: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, tc_inv_pending(ctx, pre, g),
        g.q_phase is Ready, !g.vt.ready,
        ctx.vt_base() <= addr && addr + 16 <= ctx.vt_base() + ctx.geo().feat_dim * 128,
    ensures
        smem_free_of_pending_loads(pre.pending_loads, addr, 16),
        smem_free_of_unread_stores(pre.pending_stores, addr, 16),
        smem_free_of_pending_wgmma(pre.pending_wgmmas, addr, 16),
{
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_arena_disjoint(ctx);
    assert(smem_free_of_pending_loads(pre.pending_loads, addr, 16)
        && smem_free_of_unread_stores(pre.pending_stores, addr, 16)
        && smem_free_of_pending_wgmma(pre.pending_wgmmas, addr, 16)) by {
        reveal(tc_inv_pending);
        assert forall|i: int| 0 <= i < pre.pending_loads.len() implies
            !spans_overlap((#[trigger] pre.pending_loads[i]).smem_addr, pre.pending_loads[i].total_bytes, addr, 16) by {
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
        }
        assert forall|i: int| 0 <= i < pre.pending_stores.len() implies
            !spans_overlap((#[trigger] pre.pending_stores[i]).smem_addr, pre.pending_stores[i].total_bytes, addr, 16) by {
            touch(pre.pending_stores[i]);
        }
        assert forall|i: int| #![trigger pre.pending_wgmmas[i]] 0 <= i < pre.pending_wgmmas.len() implies
            forall|r: int| #[trigger] pre.pending_wgmmas[i].smem_rows.contains(r) ==> !spans_overlap(r, 16, addr, 16) by {
            let pw = pre.pending_wgmmas[i];
            assert(tc_pending_wgmma_ok(ctx, g, pw) && pw.d_reg_ids == regf32_seq_set(ctx.plan.lp.s_regs@));
            let cs2 = choose|cs2: nat| cs2 < ctx.geo().stages && g.slots[cs2 as int] is Readable
                && (forall|r: int| #[trigger] pw.smem_rows.contains(r) ==>
                    (ctx.q_wg_smem_base(pw.warpgroup as int) <= r && r + 16 <= ctx.q_wg_smem_base(pw.warpgroup as int) + (ctx.geo().q_wg_bytes as int))
                    || (ctx.k_slot_addr(cs2, 0) <= r && r + 16 <= ctx.k_slot_addr(cs2, 0) + (ctx.geo().kv_tile_bytes as int)));
            touch(ctx.k_slot_addr(cs2, 0));
            touch(ctx.q_tile_addr(pw.warpgroup as int, 0));
            touch(ctx.q_tile_addr(pw.warpgroup as int, 1));
        }
    }
}

proof fn lemma_vt_store_access(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    s_loc_j: (int, int),
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < (ctx.n_threads() / 32) as int,
        0 <= s_loc_j.0 < tc_vt_spw(ctx.geo()) && 0 <= s_loc_j.1 < 4,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_st_pc(ctx, s_loc_j.0, s_loc_j.1) as nat,
    ensures ({
        let (s_loc, j) = s_loc_j;
        let leader = 32 * gw;
        let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
        let spec = hopper_vt_spec(ctx, cs, tc_vt_spw(ctx.geo()) * gw + s_loc, j);
        let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
        let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, ctx.n_threads());
        let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
        forall|p: int| 0 <= p < 32 ==>
            smem_free_of_pending_loads(pre.pending_loads, #[trigger] r_st[p], 16)
            && smem_free_of_unread_stores(pre.pending_stores, r_st[p], 16)
            && smem_free_of_pending_wgmma(pre.pending_wgmmas, r_st[p], 16)
            && (forall|a: int| r_st[p] <= a < r_st[p] + 16 ==> #[trigger] smem_byte_writable(vc_w, acq_w, pre, a, false))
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
    assert forall|p: int| 0 <= p < 32 implies
        smem_free_of_pending_loads(pre.pending_loads, #[trigger] r_st[p], 16)
        && smem_free_of_unread_stores(pre.pending_stores, r_st[p], 16)
        && smem_free_of_pending_wgmma(pre.pending_wgmmas, r_st[p], 16)
        && (forall|a: int| r_st[p] <= a < r_st[p] + 16 ==> #[trigger] smem_byte_writable(vc_w, acq_w, pre, a, false)) by {
        lemma_vt_store_no_conflicts(ctx, pre, g, r_st[p]);
        assert forall|a: int| r_st[p] <= a < r_st[p] + 16 implies #[trigger] smem_byte_writable(vc_w, acq_w, pre, a, false) by {
            let col = (a - r_st[p]) / 2;
            let a0 = r_st[p] + 2 * col;
            assert(0 <= col < 8 && (a == a0 || a == a0 + 1));
            lemma_hopper_row_cell(spec, p, col);
            let (qj, qd) = spec.quad_jd(p / 8);
            let dd = 8 * qd + (p % 8);
            let dj = 8 * qj + col;
            touch(spec.vt_addr(dd, dj));
            assert(a0 == tc_swz_half_addr(ctx.vt_base(), 16 * strip + dd, 16 * j + dj));
            assert(smem_byte_writable(pre.vclock[leader], pre.tma_acquired[leader], pre, a, false)) by {
                reveal(tc_inv_smem);
                touch(tc_swz_half_addr(ctx.vt_base(), 16 * strip + dd, 16 * j + dj));
                touch(pre.vclock[leader + 0]);
                touch(pre.threads[leader + 0]);
                assert((16 * strip + dd) / 16 == strip && (16 * j + dj) / 16 == j);
            }
            assert forall|u: int| 0 <= u < ctx.n_threads() implies vc_w[u] >= pre.vclock[leader][u] by {
                lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, ctx.n_threads(), leader, u);
            }
            if pre.smem_tma_sync.dom().contains(a) {
                lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 32, leader, pre.smem_tma_sync[a].0);
            }
            if pre.smem_last_reads.dom().contains(a) {
                assert forall|r: nat| #[trigger] pre.smem_last_reads[a].dom().contains(r) implies
                    (r as int) < vc_w.len() && vc_w[r as int] >= pre.smem_last_reads[a][r] by {
                    assert(vc_w[r as int] >= pre.vclock[leader][r as int]);
                }
            }
        }
    }
}

proof fn lemma_vt_store_sources(
    ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int, pos: (int, int), vals: [Reg32; 4],
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        cta_state_shapes(pre, ctx.n_threads()), 0 <= gw < ctx.n_threads() / 32,
        tc_vt_loaded_tile_ok(ctx, pre, g, gw, pos.0, pos.1),
        forall|i: int| 0 <= i < 4 ==> #[trigger] vals[i] == ctx.plan.lp.lsc@[i],
    ensures
        warp_mat::sources(hopper_vt_env(ctx).warp_state(pre, gw), vals),
        forall|l: int, i: int, h: int| 0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 ==>
            #[trigger] pre.packed_regs[32 * gw + l].dom().contains((vals[i].id, h)),
{
    lemma_hopper_ctx_basics(ctx);
    let leader = 32 * gw;
    let w_ws = hopper_vt_env(ctx).warp_state(pre, gw);
    assert forall|l: int, i: int, h: int| 0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 implies
        spec_current_r(pre.threads[leader + l], vals[i]) is Ok
            && #[trigger] pre.packed_regs[leader + l].dom().contains((vals[i].id, h)) by {
        let (p_st, c_st) = warp_mat::matrix_coord(true, l, i, h);
        let (qj, qd) = (i % 2, i / 2);
        let dj = 8 * qj + c_st;
        let dd = 8 * qd + (p_st % 8);
        assert(0 <= dj < 16 && 0 <= dd < 16 && hopper_cell_slot(true, dj, dd) == (l, i, h));
    }
    assert forall|l: int, i: int| 0 <= l < 32 && 0 <= i < 4 implies
        #[trigger] spec_current_r(w_ws.threads[l], vals[i]) is Ok by {
        touch(pre.packed_regs[leader + l].dom().contains((vals[i].id, 0int)));
        assert(w_ws.threads[l] == pre.threads[leader + l]);
    }
}

/// Constructive safety step for `StMatrixX4B16 { trans: true }` at `vt_st_pc(ctx, s_loc, j)`.
pub proof fn lemma_hopper_step_vt_st_safe(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    s_loc_j: (int, int),
) -> (post: CtaState)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < (ctx.n_threads() / 32) as int,
        0 <= s_loc_j.0 < tc_vt_spw(ctx.geo()) && 0 <= s_loc_j.1 < 4,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_st_pc(ctx, s_loc_j.0, s_loc_j.1) as nat,
    ensures
        cta_state_shapes(post, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, gw, vt_st_pc(ctx, s_loc_j.0, s_loc_j.1) as nat),
{
    hide(tma_swizzle_addr);
    hide(smem_byte_writable);
    hide(smem_free_of_pending_wgmma);
    hide(smem_free_of_pending_loads);
    hide(smem_free_of_unread_stores);
    hide(wgmma_reg_hazard_free);
    hide(tc_vt_loaded_tile_ok);
    hide(warp_mat::sources);
    lemma_vt_store_access(ctx, pre, g, gw, s_loc_j);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_binding(ctx);
    lemma_hopper_arena_disjoint(ctx);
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

    let inst = ctx.lines()[pc as int]->Inst_inst;
    assert forall|l: int| #![trigger pre.threads[32 * gw + l]] 0 <= l < 32 implies
        wgmma_reg_hazard_free(pre.pending_wgmmas, leader + l, inst) by {
        touch(pre.threads[leader + l]);
        lemma_hopper_hazard_free_u32_u64(ctx, pre, g, leader + l, inst);
    }
    let env = hopper_vt_env(ctx);
    lemma_vt_store_sources(ctx, pre, g, gw, s_loc_j, vals);
    lemma_vt_valid_rows(ctx, pre, gw, r_st);
    lemma_model_stmatrix_pack(env, pre, (gw, pc), ctx.geo().arena_region, (vals, lsc[7], r_st))
}

pub proof fn lemma_hopper_step_vt_st_preserves(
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
        tc_cta_inv(ctx, post, g2),
        tc_wgmma_local_inv(ctx, post, g2),
{
    hide(tma_swizzle_addr);
    hide(tc_hopper_vt_ok);
    hide(spec_state_well_formed);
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
    assert(g.th.len() == n && g.vt.fenced.len() == n && g.vt.warps_done.len() == n / 32) by { reveal(tc_inv_shapes); }
    assert(vals[0] == lsc[0] && vals[1] == lsc[1] && vals[2] == lsc[2] && vals[3] == lsc[3]);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let th = #[trigger] post.threads[t];
        let old_th = pre.threads[t];
        &&& (th == old_th || (ctx.plan.lp.vt_start_pc < old_th.pc < ctx.plan.lp.vt_fence_pc && th.pc == old_th.pc + 1))
        &&& th.mem == old_th.mem && th.p == old_th.p && th.f == old_th.f && th.h == old_th.h
        &&& th.r.len() == old_th.r.len() && th.rd == old_th.rd
        &&& (spec_state_well_formed(old_th) ==> spec_state_well_formed(th))
        &&& (forall|id: u32| (id as int) < old_th.r.len() && id != ctx.plan.lp.lsc@[0].id && id != ctx.plan.lp.lsc@[1].id
            && id != ctx.plan.lp.lsc@[2].id && id != ctx.plan.lp.lsc@[3].id ==> th.r[id as int] == old_th.r[id as int])
    } by {
        if leader <= t < leader + 32 {
            touch(pre.threads[leader + (t - leader)]);
            touch(post.threads[leader + (t - leader)]);
            assert(spec_state_well_formed(pre.threads[t]) && spec_state_reg_counts_match(pre.threads[t], &ctx.p)) by { reveal(tc_inv_shapes); }
            lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], ctx.plan.regs.d0, ctx.plan.regs.desc_k, 0, pc + 1);
        }
    }
    lemma_vt_matrix_frame(ctx, pre, post, g, g2, gw);
    lemma_hopper_past_bar0(ctx, pre, g, leader);
    assert(post.threads[0].pc > ctx.plan.pcs.bar0_pc as nat) by { touch(pre.threads[0]); touch(post.threads[0]); }
    assert forall|t: int| 0 <= t < n implies
        ((#[trigger] post.threads[t]).pc > ctx.plan.pcs.bar0_pc as nat) == (pre.threads[t].pc > ctx.plan.pcs.bar0_pc as nat) by {
        touch(pre.threads[t]);
        if leader <= t < leader + 32 { touch(pre.threads[leader + (t - leader)]); }
    }
    lemma_hopper_vclock_mono_barriers(ctx, pre, post, g);
    lemma_barriers_ghost_eq(ctx, post, g, g2);
    lemma_vt_st_smem_ok(ctx, pre, post, g, g2, (gw, s_loc, j));
    lemma_vt_st_local(ctx, pre, post, g, gw, s_loc_j);
    g2
}

} // verus!
