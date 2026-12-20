//! Hopper (`TcBackend::Wgmma`) cooperative `V -> V_T` geometry correspondence
//! and `LdMatrixX4B16 { trans: false }` safety + preservation proofs (`vt_ld_pc`).
pub use super::cta_wgmma_vt_rows::*;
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

proof fn lemma_vt_load_access(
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
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_ld_pc(ctx, s_loc_j.0, s_loc_j.1) as nat,
    ensures ({
        let (s_loc, j) = s_loc_j;
        let leader = 32 * gw;
        let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
        let spec = hopper_vt_spec(ctx, cs, tc_vt_spw(ctx.geo()) * gw + s_loc, j);
        let r_ld = Seq::new(32, |p: int| spec.hopper_ld_row(p));
        let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, ctx.n_threads());
        let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
        &&& (forall|p: int| 0 <= p < 32 ==>
            smem_free_of_pending_loads(pre.pending_loads, #[trigger] r_ld[p], 16)
            && (forall|a: int| r_ld[p] <= a < r_ld[p] + 16 ==> #[trigger] smem_byte_readable(vc_w, acq_w, pre, a, false)))
        &&& (forall|p: int, c: int| 0 <= p < 32 && 0 <= c < 8 ==> {
            let ma = #[trigger] (r_ld[p] + 2 * c);
            smem_halves(pre.smem).dom().contains(ma) && smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some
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
    assert forall|p: int| 0 <= p < 32 implies
        smem_free_of_pending_loads(pre.pending_loads, #[trigger] r_ld[p], 16)
        && (forall|a: int| r_ld[p] <= a < r_ld[p] + 16 ==> #[trigger] smem_byte_readable(vc_w, acq_w, pre, a, false)) by {
        assert forall|i: int| 0 <= i < pre.pending_loads.len() implies
            !spans_overlap((#[trigger] pre.pending_loads[i]).smem_addr, pre.pending_loads[i].total_bytes, r_ld[p], 16) by {
            reveal(tc_inv_pending);
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
            assert forall|si: nat, h: int| #![trigger ctx.v_slot_addr(si, h)] #![trigger ctx.k_slot_addr(si, h)]
                si < ctx.geo().stages && si != cs && 0 <= h < ctx.geo().d_halves as int implies
                !spans_overlap(ctx.k_slot_addr(si, h), 8192, r_ld[p], 16)
                && !spans_overlap(ctx.v_slot_addr(si, h), 8192, r_ld[p], 16) by {
                touch(ctx.k_slot_addr(si, h));
                touch(ctx.k_slot_addr(si, 0));
            }
        }
        assert forall|a: int| r_ld[p] <= a < r_ld[p] + 16 implies #[trigger] smem_byte_readable(vc_w, acq_w, pre, a, false) by {
            assert(pre.smem.dom().contains(a));
        }
    }
    assert forall|p: int, c: int| 0 <= p < 32 && 0 <= c < 8 implies {
        let ma = #[trigger] (r_ld[p] + 2 * c);
        smem_halves(pre.smem).dom().contains(ma) && smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some
    } by {
        lemma_hopper_row_cell(spec, p, c);
        let (qj, qd) = spec.quad_jd(p / 8);
        let dj = 8 * qj + (p % 8);
        let dd = 8 * qd + c;
        touch(spec.v_addr(dj, dd));
        touch(tc_swz_half_addr(tc_kv_tile_base(ctx, cs, dh, true), 16 * j + dj, 16 * (strip % 4) + dd));
    }
}

/// Constructive safety step for `LdMatrixX4B16 { trans: false }` at `vt_ld_pc(ctx, s_loc, j)`.
pub proof fn lemma_hopper_step_vt_ld_safe(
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
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_ld_pc(ctx, s_loc_j.0, s_loc_j.1) as nat,
    ensures
        cta_state_shapes(post, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, gw, vt_ld_pc(ctx, s_loc_j.0, s_loc_j.1) as nat),
{
    hide(tma_swizzle_addr);
    hide(smem_byte_readable);
    lemma_vt_load_access(ctx, pre, g, gw, s_loc_j);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_binding(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_vt_ld_proj(ctx, pre, g, gw, s_loc_j);
    let (s_loc, j) = s_loc_j;
    let pc = vt_ld_pc(ctx, s_loc, j) as nat;
    let leader = 32 * gw;
    let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
    let dh = strip / 4;
    let iter = g.vt.iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    let lsc = ctx.plan.lp.lsc@;
    let vals = lemma_vt_matrix_lines(ctx, s_loc, j).0;
    touch(pre.threads[leader + 0]);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_ld = Seq::new(32, |p: int| spec.hopper_ld_row(p));
    lemma_hopper_vt_spec_rows(ctx, cs, strip, j);

    let inst = ctx.lines()[pc as int]->Inst_inst;
    assert forall|l: int| #![trigger pre.threads[32 * gw + l]] 0 <= l < 32 implies
        wgmma_reg_hazard_free(pre.pending_wgmmas, leader + l, inst) by {
        touch(pre.threads[leader + l]);
        lemma_hopper_hazard_free_u32_u64(ctx, pre, g, leader + l, inst);
    }
    let env = hopper_vt_env(ctx);
    let w_ws = env.warp_state(pre, gw);
    touch(ctx.k_slot_addr(cs, dh));
    lemma_vt_valid_rows(ctx, pre, gw, r_ld);
    assert(warp_mat::destinations(w_ws, vals)) by {
        assert(vals[0] == lsc[0] && vals[1] == lsc[1] && vals[2] == lsc[2] && vals[3] == lsc[3]);
        assert forall|p: int| 0 <= p < 32 implies {
            let nr = #[trigger] w_ws.threads[p].r.len();
            vals[0].id < nr && vals[1].id < nr && vals[2].id < nr && vals[3].id < nr
        } by {
            assert(w_ws.threads[p] == pre.threads[leader + p]);
        }
    }
    lemma_model_ldmatrix_pack(env, pre, (gw, pc), ctx.geo().arena_region, (vals, lsc[7], r_ld))
}

/// Preservation of `tc_cta_inv && tc_wgmma_local_inv` across `LdMatrixX4B16 { trans: false }` at `vt_ld_pc`.
proof fn lemma_vt_ld_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    s_loc_j: (int, int),
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < (ctx.n_threads() / 32) as int,
        0 <= s_loc_j.0 < tc_vt_spw(ctx.geo()) && 0 <= s_loc_j.1 < 4,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_ld_pc(ctx, s_loc_j.0, s_loc_j.1) as nat,
        cta_state_shapes(post, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, gw, vt_ld_pc(ctx, s_loc_j.0, s_loc_j.1) as nat),
    ensures
        tc_wgmma_local_inv(ctx, post, g),
{
    hide(tc_vt_warp_epoch_of);
    hide(tc_vt_strip_lane_ok);
    hide(tma_swizzle_addr);
    hide(tc_hopper_wg_ok);
    hide(tc_swz_half_addr);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_hopper_regs_disjoint(ctx);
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
    let vals = lemma_vt_matrix_lines(ctx, s_loc, j).0;
    touch(pre.threads[leader + 0]);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_ld = Seq::new(32, |p: int| spec.hopper_ld_row(p));
    lemma_hopper_vt_spec_rows(ctx, cs, strip, j);

    lemma_model_ldmatrix_unpack(hopper_vt_env(ctx), pre, post, (gw, pc), (vals, lsc[7], r_ld));
    let tr = HopperTransposeStep { pre, mid: post, post, pc_ld: pc, pc_st: pc, addr_ld: lsc[7], addr_st: lsc[7], regs_r4: vals };
    lemma_hopper_ld_v_tile(hopper_vt_tctx(ctx, gw), spec, tr);
    let n = ctx.n_threads();
    lemma_vt_active(ctx, pre, g, leader);
    touch(post.threads[leader + 0]);
    reveal(spec_smem_write_observed);
    reveal(tc_wgmma_local_inv);
    assert(tc_hopper_global_ok(ctx, post, g)) by {
        assert(post.vclock[leader][leader] == vclock_join_range(pre.vclock, leader, leader + 32, n)[leader] + 1);
        assert forall|a: int, r: nat| #[trigger] post.smem_last_reads.dom().contains(a)
            && #[trigger] post.smem_last_reads[a].dom().contains(r) implies
            (r as int) < n && post.smem_last_reads[a][r] <= post.vclock[r as int][r as int] by {
            if r != leader as nat || post.smem_last_reads.get(a) == pre.smem_last_reads.get(a) {
                assert(pre.smem_last_reads.dom().contains(a) && pre.smem_last_reads[a].dom().contains(r));
            }
        }
        assert(ctx.plan.lp.vt_start_pc as nat <= post.threads[leader].pc <= ctx.plan.lp.wgmma_wait_s2_pc as nat);
    }
    touch(post.threads[0]);
    assert(tc_vt_loaded_tile_ok(ctx, post, g, gw, s_loc, j)) by {
        assert(tc_kv_tile_ok(ctx, pre, cs, dh, true, iter, ep)) by {
            reveal(tc_inv_smem);
            touch(g.slots[cs as int]);
            touch(tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, ep));
        }
        reveal(tc_kv_tile_ok);
        assert forall|dj: int, dd: int| 0 <= dj < 16 && 0 <= dd < 16 implies {
            let (lane, i, h) = #[trigger] hopper_cell_slot(true, dj, dd);
            let tid = leader + lane;
            let hv = ctx.v_half((iter as int) * 64 + 16 * j + dj, 16 * strip + dd);
            &&& spec_current_r(post.threads[tid], lsc[i]) matches Ok(w) && 0 <= w <= u32::MAX && bf16_half(w as u32, h) == hv
            &&& post.packed_regs[tid].get((lsc[i].id, h)) == Some(Cut::point(Storage::Bf16.decode(hv as int)))
        } by {
            touch(hopper_ld_cell_ok(spec, tr, gw, dj, dd));
            touch(spec.v_addr(dj, dd));
            touch(tc_swz_half_addr(tc_kv_tile_base(ctx, cs, dh, true), 16 * j + dj, 16 * (strip % 4) + dd));
        }
    }
    assert forall|d: int, j2: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j2)]
        0 <= d < ctx.geo().feat_dim as int && 0 <= j2 < 64 implies vt_unpub_cell_ok(ctx, post, g, d, j2) by {
        assert(g.vt.fenced.len() == n && g.vt.warps_done.len() == n / 32) by { reveal(tc_inv_shapes); }
        super::cta_wgmma_inv_frame::lemma_frame_vt_unpub_cell(ctx, pre, post, g, g, (d, j2));
    }
    assert(vals[0] == lsc[0] && vals[1] == lsc[1] && vals[2] == lsc[2] && vals[3] == lsc[3]);
    assert(g.vt.warps_done.len() == n / 32 && g.vt.fenced.len() == n) by { reveal(tc_inv_shapes); }
    lemma_vt_matrix_local(ctx, pre, post, g, g, (gw, s_loc, j, false));
    lemma_vt_wg_frame(ctx, pre, post, g, g);
}

pub proof fn lemma_hopper_step_vt_ld_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    s_loc_j: (int, int),
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < (ctx.n_threads() / 32) as int,
        0 <= s_loc_j.0 < tc_vt_spw(ctx.geo()) && 0 <= s_loc_j.1 < 4,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == vt_ld_pc(ctx, s_loc_j.0, s_loc_j.1) as nat,
        cta_state_shapes(post, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, gw, vt_ld_pc(ctx, s_loc_j.0, s_loc_j.1) as nat),
    ensures
        tc_cta_inv(ctx, post, g),
        tc_wgmma_local_inv(ctx, post, g),
{
    hide(tma_swizzle_addr);
    hide(tc_hopper_vt_ok);
    hide(spec_state_well_formed);
    hide(smem_byte_readable);
    hide(smem_byte_writable);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_vt_ld_proj(ctx, pre, g, gw, s_loc_j);
    let (s_loc, j) = s_loc_j;
    let pc = vt_ld_pc(ctx, s_loc, j) as nat;
    let leader = 32 * gw;
    let strip = tc_vt_spw(ctx.geo()) * gw + s_loc;
    let dh = strip / 4;
    let iter = g.vt.iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    let lsc = ctx.plan.lp.lsc@;
    let vals = lemma_vt_matrix_lines(ctx, s_loc, j).0;
    touch(pre.threads[leader + 0]);
    let spec = hopper_vt_spec(ctx, cs, strip, j);
    let r_ld = Seq::new(32, |p: int| spec.hopper_ld_row(p));
    lemma_hopper_vt_spec_rows(ctx, cs, strip, j);

    lemma_model_ldmatrix_unpack(hopper_vt_env(ctx), pre, post, (gw, pc), (vals, lsc[7], r_ld));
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
            assert(post.threads[t].pc == pc + 1);
        }
    }
    lemma_vt_matrix_frame(ctx, pre, post, g, g, gw);
    lemma_hopper_past_bar0(ctx, pre, g, leader);
    assert(post.threads[0].pc > ctx.plan.pcs.bar0_pc as nat) by { touch(pre.threads[0]); touch(post.threads[0]); }
    assert forall|t: int| 0 <= t < n implies
        ((#[trigger] post.threads[t]).pc > ctx.plan.pcs.bar0_pc as nat) == (pre.threads[t].pc > ctx.plan.pcs.bar0_pc as nat) by {
        touch(pre.threads[t]);
        if leader <= t < leader + 32 { touch(post.threads[leader + (t - leader)]); }
    }
    lemma_hopper_vclock_mono_barriers(ctx, pre, post, g);
    let mid = CtaState { smem_last_reads: pre.smem_last_reads, ..post };
    assert(cta_state_shapes(mid, n)) by { reveal(tc_inv_shapes); }
    assert forall|t: int| 0 <= t < n implies
        ((#[trigger] mid.threads[t]).pc > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[t].pc > ctx.plan.lp.vt_bar_post_pc as nat)
        && ((ctx.plan.lp.vt_start_pc as nat <= mid.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)
            ==> (ctx.plan.lp.vt_start_pc as nat <= pre.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)) by {
        touch(pre.threads[t]);
        if leader <= t < leader + 32 { touch(post.threads[leader + (t - leader)]); }
    }
    lemma_hopper_vclock_mono_smem(ctx, pre, mid, g);
    lemma_vt_active(ctx, pre, g, leader);
    touch(post.threads[leader + 0]);
    assert(post.vclock[leader][leader] == vclock_join_range(pre.vclock, leader, leader + 32, n)[leader] + 1);
    touch(ctx.k_slot_addr(cs, dh));
    assert forall|r: int| #[trigger] int_seq_set(r_ld).contains(r) implies
        ctx.v_slot_addr(cs, dh) <= r && r + 16 <= ctx.v_slot_addr(cs, dh) + 8192 by {
        crate::tiled::pipeline::cta_mma_inv::lemma_int_seq_set_elem(r_ld, r);
        let p = choose|p: int| 0 <= p < 32 && r_ld[p] == r;
        touch(r_ld[p]);
    }
    lemma_hopper_record_reads(ctx, mid, post, g, (cs, leader), int_seq_set(r_ld));
    lemma_vt_ld_local(ctx, pre, post, g, gw, s_loc_j);
}

} // verus!
