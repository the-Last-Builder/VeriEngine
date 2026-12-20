//! Preservation of the output image across one warp store.
use super::cta_ctx::*;
use super::cta_epi_access::*;
use super::cta_epi_fence::*;
use super::cta_epi_frame::*;
use super::cta_epi_geom::*;
use super::cta_epi_inv::*;
use super::cta_epi_lane::*;
use super::cta_epi_plan::*;
use super::cta_epi_rows::*;
use super::cta_epi_smem::*;
use super::cta_epi_st_plan::*;
use super::cta_epi_store_model::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_vt_rows::*;
use super::plan_pat::*;
use super::v_transpose_step::*;
use verikernel_model::fragments::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_warp_ghost(g: TcCtaGhost, gw: int) -> TcCtaGhost {
    TcCtaGhost {
        epi: TcEpiGhost {
            warps_done: g.epi.warps_done.update(gw, g.epi.warps_done[gw] + 1),
            ..g.epi
        },
        ..g
    }
}

pub open spec fn epi_store_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    pc: nat,
) -> bool {
    &&& ctx.wf() && tc_cta_inv(ctx, pre, g) && tc_epi_local_inv(ctx, pre, g)
    &&& epi_warp_ready(ctx, pre, gw, pc)
    &&& cta_state_shapes(post, ctx.n_threads()) && hopper_vt_env(ctx).step_warp(pre, post, gw, pc)
}

proof fn lemma_epi_stored(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    pc: nat,
)
    requires
        epi_store_step(ctx, pre, post, g, gw, pc),
    ensures
        ({
            let ord = epi_st_ord(ctx, pc);
            let w = gw / 4;
            let d = ord / 4;
            forall|r: int, c: int|
                0 <= r < 64 && 0 <= c < 64 && r / 16 == gw % 4 && c / 16 == ord % 4 ==> {
                    let a = #[trigger] tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c);
                    let row = ctx.q_cta_row0() + 64 * w + r;
                    let col = 64 * d + c;
                    &&& smem_halves(post.smem).dom().contains(a)
                    &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, a) == Some(
                        tc_out_ideal(ctx, row, col),
                    )
                    &&& tc_out_bf16_ok(ctx, row, col, smem_halves(post.smem)[a])
                }
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(epi_pack);
    hide(warp_mat::valid_rows);
    hide(warp_mat::sources);
    hide(swizzled_xor128b_at);
    hide(tc_epi_norm_ok);
    hide(epi_bytes);
    hide(epi_queue);
    hide(bf16_half);
    hide(smem_halves);
    hide(smem_ideal_typed);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_st_decode(ctx, pc);
    lemma_epi_warp_inputs(ctx, pre, g, gw, pc);
    reveal(tc_inv_shapes);
    reveal(tc_epi_local_inv);
    let ord = epi_st_ord(ctx, pc);
    let rows = epi_rows(ctx, gw, ord);
    let e = ctx.plan.epi;
    let w = gw / 4;
    let d = ord / 4;
    lemma_cta_step_stmatrix(
        hopper_vt_tctx(ctx, gw),
        StMatrixStepArgs {
            pre,
            post,
            pc,
            vals_r4: e.v_regs,
            addr_r: e.st_addr_r,
            trans: false,
            row_addrs: rows,
        },
    );
    assert forall|r: int, c: int|
        0 <= r < 64 && 0 <= c < 64 && r / 16 == gw % 4 && c / 16 == ord % 4 implies {
        let a = #[trigger] tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c);
        let row = ctx.q_cta_row0() + 64 * w + r;
        let col = 64 * d + c;
        &&& smem_halves(post.smem).dom().contains(a)
        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, a) == Some(tc_out_ideal(ctx, row, col))
        &&& tc_out_bf16_ok(ctx, row, col, smem_halves(post.smem)[a])
    } by {
        let lane = 4 * (r % 8) + (c % 8) / 2;
        let i = (r % 16) / 8 + 2 * ((c % 16) / 8);
        let h = c % 2;
        let t = 32 * gw + lane;
        let p = 8 * i + lane / 4;
        lemma_epi_lane(ctx, gw, ord, r, c);
        lemma_epi_row_byte(ctx, gw, ord, p, 2 * (c % 8));
        let a = tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c);
        assert(warp_mat::matrix_addr(rows, false, lane, i, h) == a);
        assert(tc_epi_st_ok(ctx, pre, g, t) && pre.threads[t].pc == pc);
        assert(epi_st_sub(ctx, pc) >= 10);
        assert(epi_pack(ctx, pre, g, t, ord, i));
        lemma_epi_lane_value(ctx, pre, g, t, ord, (i, h));
        let ma = warp_mat::matrix_addr(rows, false, lane, i, h);
        assert(smem_halves(post.smem).dom().contains(ma));
        assert(smem_halves(post.smem)[ma] == bf16_half(
            spec_current_r(pre.threads[t], e.v_regs[i])->Ok_0 as u32,
            h,
        ));
        assert(smem_ideal_typed(Storage::Bf16, post.smem_ideal, ma) == pre.packed_regs[t].get(
            (e.v_regs[i].id, h),
        ));
    }
}

pub proof fn lemma_epi_warp_cells(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    pc: nat,
)
    requires
        epi_store_step(ctx, pre, post, g, gw, pc),
        epi_clock(pre, post),
    ensures
        epi_cells(ctx, post, epi_warp_ghost(g, gw)),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(smem_byte_writable);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_st_decode(ctx, pc);
    lemma_epi_warp_inputs(ctx, pre, g, gw, pc);
    lemma_epi_cells(ctx, pre, g);
    lemma_epi_stored(ctx, pre, post, g, gw, pc);
    reveal(tc_inv_shapes);
    reveal(tc_epi_local_inv);
    let ord = epi_st_ord(ctx, pc);
    let rows = epi_rows(ctx, gw, ord);
    let e = ctx.plan.epi;
    lemma_epi_stmatrix_unpack(
        hopper_vt_env(ctx),
        pre,
        post,
        (gw, pc),
        (e.v_regs, e.st_addr_r, rows),
    );
    let g2 = epi_warp_ghost(g, gw);
    assert forall|w: int, d: int, r: int, c: int|
        0 <= w < ctx.geo().n_wgs && 0 <= d < ctx.geo().d_halves && 0 <= r < 64 && 0 <= c
            < 64 implies #[trigger] epi_cell(ctx, post, g2, (w, d, r, c)) by {
        let pos = (w, d, r, c);
        let a = tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c);
        if gw == 4 * w + r / 16 && ord == 4 * d + c / 16 {
            assert(w == gw / 4 && d == ord / 4 && r / 16 == gw % 4 && c / 16 == ord % 4);
            assert(smem_halves(post.smem).dom().contains(a));
        } else {
            lemma_epi_footprint(ctx, gw, ord, pos);
            assert(post.smem.get(a) == pre.smem.get(a) && post.smem.get(a + 1) == pre.smem.get(
                a + 1,
            ));
            lemma_epi_keep_cell(ctx, pre, post, g, g2, pos);
        }
    }
}

proof fn lemma_epi_delta(ctx: TcCtaCtx, g: TcCtaGhost, gw: int, ord: int, a: int)
    requires
        ctx.wf(),
        0 <= gw < ctx.n_threads() / 32,
        0 <= ord < 4 * ctx.geo().d_halves,
        epi_in_q(ctx, a),
        g.epi.warps_done.len() == ctx.n_threads() / 32,
        g.epi.warps_done[gw] == ord,
    ensures
        epi_written(ctx, epi_warp_ghost(g, gw).epi, a) == (epi_wb(epi_rows(ctx, gw, ord)).contains(
            a,
        ) || epi_written(ctx, g.epi, a)),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(epi_written);
    hide(warp_mat::footprint);
    lemma_epi_geometry(ctx);
    let g2 = epi_warp_ghost(g, gw);
    let (w, d, r, c, b) = lemma_epi_linear(ctx, a);
    lemma_epi_footprint(ctx, gw, ord, (w, d, r, c));
    lemma_epi_written(ctx, g.epi, (w, d, r, c));
    lemma_epi_written(ctx, g2.epi, (w, d, r, c));
    assert(0 <= 4 * w + r / 16 < ctx.n_threads() / 32);
    if gw == 4 * w + r / 16 {
        assert(g2.epi.warps_done[gw] == ord + 1);
    } else {
        assert(g2.epi.warps_done[4 * w + r / 16] == g.epi.warps_done[4 * w + r / 16]);
    }
}

proof fn lemma_epi_lane_clock(post: CtaState, t: int, clk: nat, l: int)
    requires
        0 <= l < 32,
        forall|i: int| 0 <= i < 32 ==> (#[trigger] post.vclock[t + i])[t] == clk,
    ensures
        post.vclock[t + l][t] == clk,
{
}

pub proof fn lemma_epi_warp_bytes(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    pc: nat,
)
    requires
        epi_store_step(ctx, pre, post, g, gw, pc),
        epi_clock(pre, post),
    ensures
        epi_bytes(ctx, post, epi_warp_ghost(g, gw)),
        epi_other(ctx, pre, post),
        forall|a: int| #[trigger]
            post.smem_unpublished_generic.dom().contains(a) ==> {
                let o = post.smem_unpublished_generic[a] as int;
                &&& o < ctx.n_threads() && post.smem_last_write.dom().contains(a)
                    && spec_smem_write_observed(post, o, a)
            },
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(warp_mat::footprint);
    hide(warp_mat::sources);
    hide(warp_mat::valid_rows);
    hide(warp_mat::disjoint_rows);
    hide(swizzled_xor128b_at);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_st_decode(ctx, pc);
    lemma_epi_warp_inputs(ctx, pre, g, gw, pc);
    reveal(tc_inv_shapes);
    reveal(tc_inv_smem);
    reveal(tc_epi_local_inv);
    let g2 = epi_warp_ghost(g, gw);
    let ord = epi_st_ord(ctx, pc);
    let rows = epi_rows(ctx, gw, ord);
    lemma_epi_rows(ctx, gw, ord);
    let wb = epi_wb(rows);
    let e = ctx.plan.epi;
    let t = 32 * gw;
    lemma_epi_stmatrix_unpack(
        hopper_vt_env(ctx),
        pre,
        post,
        (gw, pc),
        (e.v_regs, e.st_addr_r, rows),
    );
    let clk = vclock_join_range(pre.vclock, t, t + 32, ctx.n_threads())[t] + 1;
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] post.vclock[t + l])[t] == clk && t
        < post.vclock[t + l].len() by {
        assert(pre.threads[t + l].pc == pc);
    }
    lemma_epi_lane_clock(post, t, clk, 0);
    lemma_epi_store_owners(rows, post, t, clk);
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        &&& epi_in_q(ctx, a) && !g2.epi.fenced[o] && o < ctx.n_threads()
        &&& post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o, a)
    } by {
        let o = post.smem_unpublished_generic[a] as int;
        if wb.contains(a) {
            assert(t <= o < t + 32);
            assert(pre.threads[t + (o - t)].pc == pc);
            assert(!g.epi.fenced[o]);
        } else {
            assert(post.smem.get(a) == pre.smem.get(a));
            assert(pre.smem_unpublished_generic.dom().contains(a));
            assert(spec_smem_write_observed(post, o, a)) by {
                reveal(spec_smem_write_observed);
                let w = pre.smem_last_write[a].0 as int;
                assert(post.vclock[o][w] >= pre.vclock[o][w]);
            }
        }
    }
    assert forall|a: int| epi_in_q(ctx, a) implies {
        &&& #[trigger] post.smem.dom().contains(a)
        &&& post.smem_last_write.dom().contains(a) == epi_written(ctx, g2.epi, a)
        &&& (post.smem_last_write.dom().contains(a) ==> {
            let (w, clk) = post.smem_last_write[a];
            &&& !post.smem_tma_sync.dom().contains(a)
            &&& w < ctx.n_threads() && post.vclock[w as int][w as int] >= clk
            &&& 0 <= post.smem[a] < 256
        })
    } by {
        lemma_epi_delta(ctx, g, gw, ord, a);
        if wb.contains(a) {
            let fp = warp_mat::footprint(rows);
            assert(fp.contains(a) || fp.contains(a - 1));
            assert(0 <= post.smem[a] < 256);
            assert(post.vclock[t][t] == clk);
        } else {
            assert(post.smem.get(a) == pre.smem.get(a));
            assert(pre.smem.dom().contains(a));
            if pre.smem_last_write.dom().contains(a) {
                let u = pre.smem_last_write[a].0 as int;
                assert(post.vclock[u][u] >= pre.vclock[u][u]);
            }
        }
    }
}

pub proof fn lemma_epi_warp_lane(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    t: int,
)
    requires
        ctx.wf(),
        tc_epi_st_ok(ctx, pre, g, t),
        0 <= t < ctx.n_threads(),
        0 <= gw < ctx.n_threads() / 32,
        g.epi.warps_done.len() == ctx.n_threads() / 32,
        pre.packed_regs == post.packed_regs,
        if t / 32 == gw {
            epi_pc_is_warp(ctx, pre.threads[t].pc) && post.threads[t] == spec_with_pc(
                pre.threads[t],
                pre.threads[t].pc + 1,
            )
        } else {
            post.threads[t] == pre.threads[t]
        },
    ensures
        tc_epi_st_ok(ctx, post, epi_warp_ghost(g, gw), t),
{
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    let g2 = epi_warp_ghost(g, gw);
    let pc = pre.threads[t].pc;
    let ord = epi_st_ord(ctx, pc);
    if t / 32 == gw {
        lemma_epi_layout(ctx);
        assert(g2.epi.warps_done[gw] == ord + 1);
        assert(epi_done(ctx, pc + 1) == ord + 1);
        if pc + 1 < ctx.plan.pcs.epi_fence_pc as nat {
            assert(epi_st_sub(ctx, pc + 1) <= 0);
        }
    } else {
        assert(g2.epi.warps_done[t / 32] == g.epi.warps_done[t / 32]);
        assert forall|k: int| #[trigger]
            epi_pack(ctx, post, g2, t, ord, k) == epi_pack(ctx, pre, g, t, ord, k) by {}
    }
}

pub proof fn lemma_epi_st_warp_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    pc: nat,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_warp_ready(ctx, pre, gw, pc),
        cta_state_shapes(post, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, gw, pc),
    ensures
        tc_cta_inv(ctx, post, g2),
        tc_epi_local_inv(ctx, post, g2),
        g2 == epi_warp_ghost(g, gw),
        post.pending_wgmmas == pre.pending_wgmmas,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]).pc >= pre.threads[t].pc,
        forall|l: int| 0 <= l < 32 ==> (#[trigger] post.threads[32 * gw + l]).pc == pc + 1,
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tc_epi_st_ok);
    hide(tc_epi_norm_ok);
    hide(epi_bytes);
    hide(epi_queue);
    hide(epi_cell);
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(warp_mat::footprint);
    hide(warp_mat::sources);
    hide(warp_mat::valid_rows);
    hide(warp_mat::disjoint_rows);
    hide(swizzled_xor128b_at);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_st_decode(ctx, pc);
    lemma_epi_warp_inputs(ctx, pre, g, gw, pc);
    reveal(tc_inv_shapes);
    reveal(tc_epi_local_inv);
    let ord = epi_st_ord(ctx, pc);
    let rows = epi_rows(ctx, gw, ord);
    let e = ctx.plan.epi;
    lemma_epi_stmatrix_unpack(
        hopper_vt_env(ctx),
        pre,
        post,
        (gw, pc),
        (e.v_regs, e.st_addr_r, rows),
    );
    let g2 = epi_warp_ghost(g, gw);
    lemma_epi_clock(pre, post);
    lemma_epi_warp_cells(ctx, pre, post, g, gw, pc);
    lemma_epi_warp_bytes(ctx, pre, post, g, gw, pc);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let a = #[trigger] pre.threads[t];
        let b = post.threads[t];
        &&& b == spec_with_pc(a, b.pc)
        &&& (b.pc == a.pc || (ctx.plan.pcs.epi_st_pc as nat <= a.pc
            <= ctx.plan.pcs.epi_fence_pc as nat && b.pc == a.pc + 1))
        &&& g2.epi.fenced[t] == (b.pc > ctx.plan.pcs.epi_fence_pc as nat)
        &&& tc_epi_st_ok(ctx, post, g2, t)
    } by {
        assert(tc_epi_st_ok(ctx, pre, g, t));
        if t / 32 == gw {
            lemma_epi_lane_ready(ctx, pre, g, gw, pc, t - 32 * gw);
            assert(pre.threads[t].pc == pc && post.threads[t].pc == pc + 1);
        } else {
            assert(post.threads[t] == pre.threads[t]);
        }
        lemma_epi_warp_lane(ctx, pre, post, g, gw, t);
        assert(g.epi.fenced[t] == (pre.threads[t].pc > ctx.plan.pcs.epi_fence_pc as nat));
    }
    lemma_epi_stage_frame(ctx, pre, post, g, g2);
    g2
}

} // verus!
