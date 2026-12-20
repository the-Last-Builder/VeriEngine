//! Hopper (`TcBackend::Wgmma`) PC landmarks, warpgroup/warp collective epochs,
//! pending WGMMA filters, and per-PC intermediate scratch specifications.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_pat_sound::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use super::types::*;
use super::v_transpose_hopper::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Stage-1 `WgmmaFence` PC.
pub open spec fn s1_fence_pc(ctx: TcCtaCtx) -> int {
    wgmma_s1_fence_pc(ctx.geo(), ctx.plan.pcs.stage1_pc as int)
}

/// Stage-1 `WgmmaMmaAsyncSsBf16` PC for `step in 0 .. 4 * d_halves`.
pub open spec fn s1_issue_pc(ctx: TcCtaCtx, step: int) -> int {
    let pf = s1_fence_pc(ctx);
    if step == 0 {
        pf + 1
    } else if step < 4 {
        pf + 4 + 3 * (step - 1)
    } else if step == 4 {
        pf + 11
    } else {
        pf + 14 + 3 * (step - 5)
    }
}

/// Stage-1 `WgmmaCommitGroup` PC (`after_s1_pc - 1`).
pub open spec fn s1_commit_pc(ctx: TcCtaCtx) -> int {
    s1_fence_pc(ctx) + (if ctx.geo().d_halves == 1 { 11int } else { 21int })
}

/// Stage-2 `WgmmaMmaAsyncRsBf16` PC for `kb in 0..4`.
pub open spec fn s2_issue_pc(ctx: TcCtaCtx, kb: int) -> int {
    ctx.plan.pcs.stage2_pc as int + 1 + 2 * kb
}

/// Start PC of `vt_strip_valid` for local strip index `s_loc in 0..tc_vt_spw(geo)`.
pub open spec fn vt_strip_pc(ctx: TcCtaCtx, s_loc: int) -> int {
    let vt0 = ctx.plan.lp.vt_start_pc as int;
    if tc_vt_spw(ctx.geo()) == 1 {
        vt0 + 1
    } else if s_loc == 0 {
        vt0 + 2
    } else {
        vt0 + 73
    }
}

/// Start PC of `j_tile in 0..4` inside local strip `s_loc`.
pub open spec fn vt_jtile_pc(ctx: TcCtaCtx, s_loc: int, j: int) -> int {
    vt_strip_pc(ctx, s_loc) + 7 + vt_jtile_off(j)
}

/// `LdMatrixX4B16` PC for `(s_loc, j)`.
pub open spec fn vt_ld_pc(ctx: TcCtaCtx, s_loc: int, j: int) -> int {
    vt_jtile_pc(ctx, s_loc, j) + (if j == 0 { 6int } else { 7int })
}

/// `StMatrixX4B16` PC for `(s_loc, j)`.
pub open spec fn vt_st_pc(ctx: TcCtaCtx, s_loc: int, j: int) -> int {
    vt_jtile_pc(ctx, s_loc, j) + (if j == 0 { 13int } else { 15int })
}

/// Whether `pc` lies in Hopper Stage-1 / `V -> V_T` / `arrive_ce` range.
pub open spec fn hopper_s1_pc(ctx: TcCtaCtx, pc: nat) -> bool {
    ctx.plan.pcs.stage1_pc as nat <= pc <= ctx.plan.pcs.arrive_ce_pc as nat
}

/// Whether `pc` lies in Hopper Stage-2 range `[stage2_pc .. advance_pc)`.
pub open spec fn hopper_s2_pc(ctx: TcCtaCtx, pc: nat) -> bool {
    ctx.plan.pcs.stage2_pc as nat <= pc < ctx.plan.pcs.advance_pc as nat
}

/// Whether `pc` lies in either Hopper-exclusive range.
pub open spec fn hopper_pc(ctx: TcCtaCtx, pc: nat) -> bool {
    hopper_s1_pc(ctx, pc) || hopper_s2_pc(ctx, pc)
}

/// Number of `Wgmma*` warpgroup collectives per KV loop iteration (`14` or `18`).
pub open spec fn tc_wgmma_ops_per_iter(geo: TcGeo) -> nat {
    (4 * geo.d_halves + 10) as nat
}

/// Count of Stage-1 `WgmmaMmaAsyncSsBf16` PCs strictly `< pc`.
pub open spec fn s1_issued_before(ctx: TcCtaCtx, pc: int) -> nat {
    let n_s = (4 * ctx.geo().d_halves) as int;
    if pc <= s1_issue_pc(ctx, 0) {
        0nat
    } else if pc <= s1_issue_pc(ctx, 1) {
        1nat
    } else if pc <= s1_issue_pc(ctx, 2) {
        2nat
    } else if pc <= s1_issue_pc(ctx, 3) {
        3nat
    } else if n_s == 4 || pc <= s1_issue_pc(ctx, 4) {
        4nat
    } else if pc <= s1_issue_pc(ctx, 5) {
        5nat
    } else if pc <= s1_issue_pc(ctx, 6) {
        6nat
    } else if pc <= s1_issue_pc(ctx, 7) {
        7nat
    } else {
        8nat
    }
}

/// Count of Stage-2 `WgmmaMmaAsyncRsBf16` PCs strictly `< pc`.
pub open spec fn s2_issued_before(ctx: TcCtaCtx, pc: int) -> nat {
    if pc <= s2_issue_pc(ctx, 0) {
        0nat
    } else if pc <= s2_issue_pc(ctx, 1) {
        1nat
    } else if pc <= s2_issue_pc(ctx, 2) {
        2nat
    } else if pc <= s2_issue_pc(ctx, 3) {
        3nat
    } else {
        4nat
    }
}

/// Closed-form count of `Wgmma*` collectives crossed within the current loop iteration.
pub open spec fn tc_wg_sub_epoch(ctx: TcCtaCtx, pc: nat) -> nat {
    let p = pc as int;
    let ns = (4 * ctx.geo().d_halves) as nat;
    let s2 = ctx.plan.pcs.stage2_pc as int;
    if p <= s1_fence_pc(ctx) {
        0nat
    } else if p <= s1_commit_pc(ctx) {
        1nat + s1_issued_before(ctx, p)
    } else if p <= ctx.plan.lp.wgmma_wait_s1_pc as int {
        ns + 2nat
    } else if p <= s2 {
        ns + 3nat
    } else if p <= s2 + 8 {
        ns + 4nat + s2_issued_before(ctx, p)
    } else if p <= ctx.plan.lp.wgmma_wait_s2_pc as int {
        ns + 9nat
    } else {
        ns + 10nat
    }
}

/// Closed-form total `Wgmma*` warpgroup collective epoch of `(iter, pc)`.
pub open spec fn tc_wg_epoch_of(ctx: TcCtaCtx, iter: nat, pc: nat) -> nat {
    let wgc = tc_wgmma_ops_per_iter(ctx.geo());
    if pc < ctx.plan.pcs.loop_hdr_pc as nat {
        0nat
    } else if pc < ctx.plan.pcs.loop_exit_pc as nat {
        iter * wgc + tc_wg_sub_epoch(ctx, pc)
    } else {
        ctx.num_iters() * wgc
    }
}

/// Count of `LdMatrix`/`StMatrix` warp collectives crossed inside one `vt_strip_valid`.
pub open spec fn vt_strip_warp_ops(ctx: TcCtaCtx, s_loc: int, pc: int) -> nat {
    if pc <= vt_ld_pc(ctx, s_loc, 0) {
        0nat
    } else if pc <= vt_st_pc(ctx, s_loc, 0) {
        1nat
    } else if pc <= vt_ld_pc(ctx, s_loc, 1) {
        2nat
    } else if pc <= vt_st_pc(ctx, s_loc, 1) {
        3nat
    } else if pc <= vt_ld_pc(ctx, s_loc, 2) {
        4nat
    } else if pc <= vt_st_pc(ctx, s_loc, 2) {
        5nat
    } else if pc <= vt_ld_pc(ctx, s_loc, 3) {
        6nat
    } else if pc <= vt_st_pc(ctx, s_loc, 3) {
        7nat
    } else {
        8nat
    }
}

/// Closed-form `LdMatrix`/`StMatrix` warp collective epoch inside `[vt_start_pc ..= vt_bar_post_pc]`.
pub open spec fn tc_vt_warp_epoch_of(ctx: TcCtaCtx, pc: nat) -> nat {
    let p = pc as int;
    if tc_vt_spw(ctx.geo()) == 1 {
        vt_strip_warp_ops(ctx, 0, p)
    } else if p <= vt_st_pc(ctx, 0, 3) {
        vt_strip_warp_ops(ctx, 0, p)
    } else {
        8nat + vt_strip_warp_ops(ctx, 1, p)
    }
}

/// Subsequence of `pending_wgmmas` belonging to warpgroup `wg`.
pub open spec fn wg_pending(pending: Seq<PendingWgmma>, wg: nat) -> Seq<PendingWgmma> {
    pending.filter(|pw: PendingWgmma| pw.warpgroup == wg)
}

/// Exact `TransposeTileSpec` for Hopper `V -> V_T` tile `(cs, strip, j)`.
pub open spec fn hopper_vt_spec(ctx: TcCtaCtx, cs: nat, strip: int, j: int) -> TransposeTileSpec {
    let dh = strip / 4;
    TransposeTileSpec {
        v_base: ctx.v_slot_addr(cs, dh),
        vt_base: ctx.vt_base() + 8192 * dh,
        v_stride: 64,
        vt_stride: 64,
        v_rows: 64,
        vt_rows: 64,
        j0: 16 * j,
        d0: 16 * (strip % 4),
        sw_v: SwizzleKind::Xor128B,
        sw_vt: SwizzleKind::Xor128B,
        col_major_quads: true,
    }
}

/// Universal self-dominance of vector clocks over `smem_last_write` and `smem_last_reads`.
pub open spec fn tc_hopper_vclock_wf(ctx: TcCtaCtx, st: CtaState) -> bool {
    let n = ctx.n_threads();
    &&& (forall|a: int|
        #[trigger] st.smem_last_write.dom().contains(a) ==> {
            let (w, clk) = st.smem_last_write[a];
            (w as int) < n && clk <= st.vclock[w as int][w as int]
        })
    &&& (forall|a: int, r: nat|
        #[trigger] st.smem_last_reads.dom().contains(a)
            && #[trigger] st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n
            && st.smem_last_reads[a][r] <= st.vclock[r as int][r as int])
}

/// Thread `t` attains the CTA-wide lexicographic minimum `(g.th[t].iter, st.threads[t].pc)`.
pub open spec fn tc_is_min_thread(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    &&& 0 <= t < ctx.n_threads()
    &&& forall|u: int|
        0 <= u < ctx.n_threads() ==> g.th[t].iter < g.th[u].iter || (g.th[t].iter == g.th[u].iter
            && st.threads[t].pc <= (#[trigger] st.threads[u]).pc)
}

/// Per-`ks` (`1..=3`) descriptor offset scratch check inside Stage-1.
pub open spec fn s1_desc_ks_ok(
    ctx: TcCtaCtx,
    th: ThreadState,
    q_base: int,
    k_base: int,
    pf_off: int,
    ks: int,
) -> bool {
    let pc = th.pc as int;
    let q = pf_off + 3 * (ks - 1);
    let lp = &ctx.plan.lp;
    &&& (pc == q + 1 || pc == q + 2 ==> spec_current_rd(th, lp.da_s->Some_0) == Ok(
        encode_general_wgmma_desc(q_base + 32 * ks, 16, 1024, SwizzleKind::Xor128B),
    ))
    &&& (pc == q + 2 ==> spec_current_rd(th, lp.db_s->Some_0) == Ok(
        encode_general_wgmma_desc(k_base + 32 * ks, 16, 1024, SwizzleKind::Xor128B),
    ))
}

/// Per-thread Stage-1 descriptor scratch invariant in `[stage1_pc ..= s1_commit_pc]`.
pub open spec fn tc_s1_desc_regs_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let pc = th.pc as int;
    let s1 = ctx.plan.pcs.stage1_pc as int;
    let pf = s1_fence_pc(ctx);
    let p_c = s1_commit_pc(ctx);
    let lp = &ctx.plan.lp;
    let lsc = lp.lsc@;
    let geo = ctx.geo();
    let cs = tc_c_slot(geo.stages as nat, g.th[t].iter);
    let k0 = ctx.k_slot_addr(cs, 0);
    let k1 = ctx.k_slot_addr(cs, 1);
    let wg = ctx.t_wg(t);
    &&& (pc == s1 + 1 ==> spec_current_r(th, lsc[3]) == Ok(k0 / 16))
    &&& (pc == s1 + 2 ==> spec_current_r(th, lsc[3]) == Ok((k0 / 16) % 16384))
    &&& (pc == s1 + 3 ==> spec_current_rd(th, lp.dk0->Some_0) == Ok((k0 / 16) % 16384))
    &&& (s1 + 4 <= pc <= p_c ==> spec_current_rd(th, lp.dk0->Some_0) == Ok(
        encode_general_wgmma_desc(k0, 16, 1024, SwizzleKind::Xor128B),
    ))
    &&& (geo.d_halves == 2 ==> {
        &&& (pc == s1 + 5 ==> spec_current_r(th, lsc[3]) == Ok(k1))
        &&& (pc == s1 + 6 ==> spec_current_r(th, lsc[4]) == Ok(k1 / 16))
        &&& (pc == s1 + 7 ==> spec_current_r(th, lsc[4]) == Ok((k1 / 16) % 16384))
        &&& (pc == s1 + 8 ==> spec_current_rd(th, lp.dk1->Some_0) == Ok((k1 / 16) % 16384))
        &&& (s1 + 9 <= pc <= p_c ==> spec_current_rd(th, lp.dk1->Some_0) == Ok(
            encode_general_wgmma_desc(k1, 16, 1024, SwizzleKind::Xor128B),
        ))
    })
    &&& s1_desc_ks_ok(ctx, th, ctx.q_tile_addr(wg, 0), k0, pf + 2, 1)
    &&& s1_desc_ks_ok(ctx, th, ctx.q_tile_addr(wg, 0), k0, pf + 2, 2)
    &&& s1_desc_ks_ok(ctx, th, ctx.q_tile_addr(wg, 0), k0, pf + 2, 3)
    &&& (geo.d_halves == 2 ==> {
        &&& s1_desc_ks_ok(ctx, th, ctx.q_tile_addr(wg, 1), k1, pf + 12, 1)
        &&& s1_desc_ks_ok(ctx, th, ctx.q_tile_addr(wg, 1), k1, pf + 12, 2)
        &&& s1_desc_ks_ok(ctx, th, ctx.q_tile_addr(wg, 1), k1, pf + 12, 3)
    })
}

/// Per-lane scratch register invariant inside one `vt_strip_valid` (`s_loc in 0..spw`).
pub open spec fn tc_vt_strip_lane_ok(
    ctx: TcCtaCtx,
    th: ThreadState,
    cs: nat,
    gw: int,
    lane: int,
    s_loc: int,
) -> bool {
    let pc = th.pc as int;
    let p0 = vt_strip_pc(ctx, s_loc);
    let spw = tc_vt_spw(ctx.geo());
    let strip = spw * gw + s_loc;
    let lsc = ctx.plan.lp.lsc@;
    let dst_row = 16 * strip + (lane % 8) + (lane / 16) * 8;
    let src_col = (strip % 4) * 32 + (lane / 16) * 16;
    let v_base = ctx.v_slot_addr(cs, strip / 4);
    (p0 <= pc < p0 + 69) ==> {
        &&& (spw == 2 ==> spec_current_r(th, lsc[11]) == Ok(strip))
        &&& (pc == p0 + 1 ==> spec_current_r(th, lsc[12]) == Ok(16 * strip))
        &&& (pc >= p0 + 2 ==> spec_current_r(th, lsc[6]) == Ok(dst_row))
        &&& (pc == p0 + 3 ==> spec_current_r(th, lsc[12]) == Ok(strip / 4))
        &&& (pc >= p0 + 4 ==> spec_current_r(th, lsc[4]) == Ok(v_base))
        &&& (pc == p0 + 5 ==> spec_current_r(th, lsc[12]) == Ok(strip % 4))
        &&& (pc == p0 + 6 ==> spec_current_r(th, lsc[12]) == Ok((strip % 4) * 32))
        &&& (pc >= p0 + 7 ==> spec_current_r(th, lsc[5]) == Ok(src_col))
        &&& (forall|j: int|
            #![trigger vt_jtile_pc(ctx, s_loc, j)]
            0 <= j < 4 ==> {
                let pj = vt_jtile_pc(ctx, s_loc, j);
                let swz0 = if j == 0 { pj } else { pj + 1 };
                let ld = vt_ld_pc(ctx, s_loc, j);
                let swz1 = if j == 0 { swz0 + 7 } else { swz0 + 8 };
                let stp = vt_st_pc(ctx, s_loc, j);
                let src_row = 16 * j + (lane % 16);
                let dst_col = 32 * j + ((lane / 8) % 2) * 16;
                &&& (j > 0 && swz0 <= pc <= ld ==> spec_current_r(th, lsc[8]) == Ok(src_row))
                &&& (swz0 <= pc <= ld ==> swz_step_ok(
                    th, lsc[7], lsc[9], lsc[10], v_base, src_row, src_col, pc - swz0,
                ))
                &&& (j > 0 && swz1 <= pc <= stp ==> spec_current_r(th, lsc[8]) == Ok(dst_col))
                &&& (swz1 <= pc <= stp ==> swz_step_ok(
                    th, lsc[7], lsc[9], lsc[10], ctx.vt_base(), dst_row, dst_col, pc - swz1,
                ))
            })
    }
}

/// Loaded `V` register fragment invariant between `ldmatrix` and `stmatrix` for `(gw, s_loc, j)`.
pub open spec fn tc_vt_loaded_tile_ok(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    gw: int,
    s_loc: int,
    j: int,
) -> bool {
    let spw = tc_vt_spw(ctx.geo());
    let strip = spw * gw + s_loc;
    let lsc = ctx.plan.lp.lsc@;
    forall|dj: int, dd: int|
        0 <= dj < 16 && 0 <= dd < 16 ==> {
            let (lane, i, h) = #[trigger] hopper_cell_slot(true, dj, dd);
            let tid = 32 * gw + lane;
            let hv = ctx.v_half((g.vt.iter as int) * 64 + 16 * j + dj, 16 * strip + dd);
            &&& spec_current_r(st.threads[tid], lsc[i]) matches Ok(w) && 0 <= w <= u32::MAX
                && bf16_half(w as u32, h) == hv
            &&& st.packed_regs[tid].get((lsc[i].id, h)) == Some(
                Cut::point(Storage::Bf16.decode(hv as int)),
            )
        }
}

/// Stage-2 entry & cross-thread weight/ideal agreement for thread `t` in `[stage2_pc .. advance_pc)`.
#[verifier::opaque]
pub open spec fn tc_hopper_s2_entry_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let regs = &ctx.plan.regs;
    let o_len = ctx.geo().o_reg_count() as int;
    let q_cta = ctx.q_cta_row0();
    let leader = 128 * ctx.t_wg(t);
    let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
    forall|oi: int|
        0 <= oi < o_len ==> {
            let row = tc_o_row(ctx, t, oi);
            let col = tc_o_col(ctx, t, oi);
            let rv = ctx.row_vecs(row, col, g.row_scores[row - q_cta]);
            let tile = #[trigger] gt.o_tile[oi];
            let acc = gt.o_acc[oi];
            &&& spec_current_f(th, regs.o_regs@[oi]) == Ok(tile.num_rescaled)
            &&& ideal_reg(th, iv, regs.o_regs@[oi]) == Some(rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator)
            &&& ((acc.mass_ge_one && Storage::F32.decode(acc.m_word) == Storage::F32.decode(tile.m_new))
                || exists|j: int|
                    tile.lo <= j < tile.hi && j <= row
                        && Storage::F32.decode(#[trigger] g.row_scores[row - q_cta][j]) == Storage::F32.decode(tile.m_new))
            &&& (forall|u: int, si: int|
                0 <= u < 128 && 0 <= si < 32
                    && st.threads[leader + u].pc >= ctx.plan.pcs.stage2_pc as nat
                    && st.threads[leader + u].pc < ctx.plan.pcs.advance_pc as nat
                    && g.th[leader + u].iter == gt.iter
                    && tc_o_row(ctx, leader + u, si) == row ==> {
                    let mi_u = if (si % 4) < 2 { g.th[leader + u].o_tile[0].m_new_ideal } else { g.th[leader + u].o_tile[2].m_new_ideal };
                    (#[trigger] g.th[leader + u].p_bf16[si]) == tile.p_bf16[tc_s_col(ctx, leader + u, si)]
                        && mi_u == tile.m_new_ideal
                })
        }
}

/// Per-cell unpublished-generic tracking for `V_T[d, j]` during cooperative transpose.
pub open spec fn vt_unpub_cell_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, d: int, j: int) -> bool {
    let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
    let strip = d / 16;
    let gw = strip / tc_vt_spw(ctx.geo());
    let step_ord = (strip % tc_vt_spw(ctx.geo())) * 4 + (j / 16);
    let any_fenced = exists|l: int| 0 <= l < 32 && #[trigger] g.vt.fenced[32 * gw + l];
    if step_ord < g.vt.warps_done[gw] as int {
        if any_fenced {
            !st.smem_unpublished_generic.dom().contains(phys) && !st.smem_unpublished_generic.dom().contains(phys + 1)
        } else {
            (st.smem_unpublished_generic.dom().contains(phys) ==>
                forall|l: int| 0 <= l < 32 ==> #[trigger] spec_smem_write_observed(st, 32 * gw + l, phys))
            && (st.smem_unpublished_generic.dom().contains(phys + 1) ==>
                forall|l: int| 0 <= l < 32 ==> #[trigger] spec_smem_write_observed(st, 32 * gw + l, phys + 1))
        }
    } else {
        !st.smem_unpublished_generic.dom().contains(phys) && !st.smem_unpublished_generic.dom().contains(phys + 1)
    }
}

} // verus!
