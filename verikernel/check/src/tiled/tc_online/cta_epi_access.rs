//! Constructive warp step, with each address and packed source checked in the pre-state.
use super::cta_ctx::*;
use super::cta_epi_bar::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_epi_rows::*;
use super::cta_epi_smem::*;
use super::cta_epi_st_plan::*;
use super::cta_epi_store_model::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_vt_rows::*;
use super::plan_pat::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use vstd::prelude::*;

verus! {

pub open spec fn epi_warp_ready(ctx: TcCtaCtx, pre: CtaState, gw: int, pc: nat) -> bool {
    &&& 0 <= gw < ctx.n_threads() / 32 && epi_pc_is_warp(ctx, pc)
    &&& forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == pc
}

pub proof fn lemma_epi_lane_ready(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    pc: nat,
    l: int,
)
    requires
        epi_warp_ready(ctx, pre, gw, pc),
        0 <= l < 32,
        tc_epi_local_inv(ctx, pre, g),
    ensures
        ({
            let t = 32 * gw + l;
            let ord = epi_st_ord(ctx, pc);
            &&& pre.threads[t].pc == pc && g.epi.warps_done[gw] == ord
            &&& spec_current_r(pre.threads[t], ctx.plan.epi.st_addr_r) == Ok(
                epi_rows(ctx, gw, ord)[l],
            )
            &&& forall|k: int| 0 <= k < 4 ==> #[trigger] epi_pack(ctx, pre, g, t, ord, k)
        }),
{
    hide(tma_swizzle_addr);
    hide(epi_pack);
    hide(epi_bytes);
    hide(epi_queue);
    hide(tc_epi_norm_ok);
    reveal(tc_epi_local_inv);
    let t = 32 * gw + l;
    assert(pre.threads[t].pc == pc);
    assert(tc_epi_st_ok(ctx, pre, g, t));
    let ord = epi_st_ord(ctx, pc);
    assert(pc == epi_st_swz(ctx, ord) + 6);
    assert(epi_st_sub(ctx, pc) >= 10);
    assert(ctx.t_wg(t) == gw / 4 && ctx.t_warp(t) == gw % 4 && ctx.t_lane(t) == l);
}

pub proof fn lemma_epi_warp_inputs(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int, pc: nat)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_warp_ready(ctx, pre, gw, pc),
    ensures
        ({
            let ord = epi_st_ord(ctx, pc);
            let rows = epi_rows(ctx, gw, ord);
            let e = ctx.plan.epi;
            let ws = hopper_vt_env(ctx).warp_state(pre, gw);
            &&& pre.pending_stores.len() == 0 && epi_drained(ctx, pre, g)
            &&& g.q_phase is ReusedForO && !g.epi.bar1_done && g.epi.warps_done[gw] == ord
            &&& warp_mat::sources(ws, e.v_regs)
            &&& warp_mat::valid_rows(
                placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0,
                ws,
                e.st_addr_r,
            )
            &&& (forall|p: int|
                0 <= p < 32 ==> {
                    let t = 32 * gw + p;
                    &&& spec_current_r(#[trigger] pre.threads[32 * gw + p], e.st_addr_r) == Ok(
                        rows[p],
                    )
                    &&& pre.warp_branch_history[t] == pre.warp_branch_history[32 * gw]
                })
            &&& (forall|l: int, i: int, h: int|
                0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 ==> #[trigger] pre.packed_regs[32 * gw
                    + l].dom().contains((e.v_regs[i].id, h)))
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tc_epi_st_ok);
    hide(epi_queue);
    hide(smem_byte_readable);
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_epi_norm_ok);
    hide(swizzled_xor128b_at);
    hide(warp_mat::footprint);
    hide(tc_out_bf16_ok);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_st_decode(ctx, pc);
    lemma_epi_arena(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
    let ord = epi_st_ord(ctx, pc);
    let rows = epi_rows(ctx, gw, ord);
    let e = ctx.plan.epi;
    let ws = hopper_vt_env(ctx).warp_state(pre, gw);
    lemma_epi_rows(ctx, gw, ord);
    lemma_epi_lane_ready(ctx, pre, g, gw, pc, 0);
    assert(tc_th_epi_ok(ctx, pre, g, 32 * gw));
    assert(tc_epi_st_ok(ctx, pre, g, 32 * gw));
    assert(!g.epi.bar1_done);
    lemma_epi_before_store(ctx, pre, g);
    assert forall|p: int| 0 <= p < 32 implies {
        let t = 32 * gw + p;
        &&& spec_current_r(#[trigger] pre.threads[32 * gw + p], e.st_addr_r) == Ok(rows[p])
        &&& pre.warp_branch_history[t] == pre.warp_branch_history[32 * gw]
        &&& ws.threads[p] == pre.threads[t]
    } by {
        let t = 32 * gw + p;
        assert(tc_th_epi_ok(ctx, pre, g, t));
        lemma_epi_lane_ready(ctx, pre, g, gw, pc, p);
        assert(ctx.t_wg(t) == gw / 4 && ctx.t_warp(t) == gw % 4 && ctx.t_lane(t) == p);
        assert(epi_st_sub(ctx, pc) >= 10);
    }
    assert forall|p: int| 0 <= p < 32 implies #[trigger] warp_mat::rows(ws, e.st_addr_r)[p]
        == rows[p] && spec_current_r(ws.threads[p], e.st_addr_r) == Ok(rows[p]) by {
        assert(ws.threads[p] == pre.threads[32 * gw + p]);
    }
    assert(warp_mat::rows(ws, e.st_addr_r) =~= rows);
    assert forall|l: int, i: int, h: int|
        0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 implies #[trigger] pre.packed_regs[32 * gw
        + l].dom().contains((e.v_regs[i].id, h)) by {
        lemma_epi_lane_ready(ctx, pre, g, gw, pc, l);
        assert(epi_pack(ctx, pre, g, 32 * gw + l, ord, i));
        assert(h == 0 || h == 1);
    }
    assert forall|l: int, i: int| 0 <= l < 32 && 0 <= i < 4 implies #[trigger] spec_current_r(
        ws.threads[l],
        e.v_regs[i],
    ) is Ok by {
        lemma_epi_lane_ready(ctx, pre, g, gw, pc, l);
        assert(epi_pack(ctx, pre, g, 32 * gw + l, ord, i));
        assert(ws.threads[l] == pre.threads[32 * gw + l]);
    }
}

proof fn lemma_epi_join_write(pre: CtaState, t: int, a: int)
    requires
        cta_state_shapes(pre, pre.threads.len()),
        0 <= t,
        t + 32 <= pre.threads.len(),
        smem_byte_writable(pre.vclock[t], pre.tma_acquired[t], pre, a, false),
    ensures
        smem_byte_writable(
            vclock_join_range(pre.vclock, t, t + 32, pre.threads.len()),
            tma_acq_join_range(pre.tma_acquired, t, t + 32),
            pre,
            a,
            false,
        ),
{
    let n = pre.threads.len();
    let vc = vclock_join_range(pre.vclock, t, t + 32, n);
    lemma_vclock_join_ge_wf(pre.vclock, t, t + 32, n, t, t);
    assert forall|u: int| 0 <= u < n implies #[trigger] vc[u] >= pre.vclock[t][u] by {
        lemma_vclock_join_ge_wf(pre.vclock, t, t + 32, n, t, u);
    }
    if pre.smem_tma_sync.dom().contains(a) {
        lemma_tma_acq_join_dom_ge(pre.tma_acquired, t, t + 32, t, pre.smem_tma_sync[a].0);
    }
    if pre.smem_last_reads.dom().contains(a) {
        assert forall|r: nat| #[trigger] pre.smem_last_reads[a].dom().contains(r) implies r
            < vc.len() && vc[r as int] >= pre.smem_last_reads[a][r] by {
            assert(vc[r as int] >= pre.vclock[t][r as int]);
        }
    }
}

pub proof fn lemma_epi_warp_next(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    pc: nat,
) -> (post: CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_warp_ready(ctx, pre, gw, pc),
    ensures
        cta_state_shapes(post, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, gw, pc),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(smem_byte_writable);
    hide(smem_byte_readable);
    hide(smem_halves);
    hide(warp_mat::footprint);
    hide(warp_mat::disjoint_rows);
    hide(swizzled_xor128b_at);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(warp_mat::sources);
    hide(warp_mat::valid_rows);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_st_decode(ctx, pc);
    lemma_epi_warp_inputs(ctx, pre, g, gw, pc);
    reveal(tc_inv_shapes);
    lemma_epi_cells(ctx, pre, g);
    let ord = epi_st_ord(ctx, pc);
    let rows = epi_rows(ctx, gw, ord);
    lemma_epi_rows(ctx, gw, ord);
    let t = 32 * gw;
    let e = ctx.plan.epi;
    let vc = vclock_join_range(pre.vclock, t, t + 32, ctx.n_threads());
    let ac = tma_acq_join_range(pre.tma_acquired, t, t + 32);
    assert forall|p: int| 0 <= p < 32 implies {
        let b = #[trigger] rows[p];
        &&& smem_free_of_pending_loads(pre.pending_loads, b, 16)
        &&& smem_free_of_unread_stores(pre.pending_stores, b, 16)
        &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, b, 16)
        &&& (forall|a: int|
            b <= a < b + 16 ==> #[trigger] smem_byte_writable(vc, ac, pre, a, false))
    } by {
        assert forall|a: int| rows[p] <= a < rows[p] + 16 implies #[trigger] smem_byte_writable(
            vc,
            ac,
            pre,
            a,
            false,
        ) by {
            let off = a - rows[p];
            let r = 16 * (gw % 4) + p % 16;
            let c = 16 * (ord % 4) + 8 * (p / 16) + off / 2;
            lemma_epi_row_byte(ctx, gw, ord, p, off);
            assert(4 * (gw / 4) + r / 16 == gw && 4 * (ord / 4) + c / 16 == ord);
            assert(epi_cell(ctx, pre, g, (gw / 4, ord / 4, r, c)));
            assert(pre.vclock[32 * (4 * (gw / 4) + r / 16) + 0] == pre.vclock[t]);
            assert(smem_byte_writable(pre.vclock[t], pre.tma_acquired[t], pre, a, false));
            lemma_epi_join_write(pre, t, a);
        }
    }
    assert forall|l: int| 0 <= l < 32 implies {
        let th = #[trigger] pre.threads[32 * gw + l];
        &&& th.pc == pc && spec_current_r(th, e.st_addr_r) == Ok(rows[l])
        &&& wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            32 * gw + l,
            ctx.lines()[pc as int]->Inst_inst,
        )
        &&& (forall|i: int, h: int|
            0 <= i < 4 && 0 <= h < 2 ==> #[trigger] pre.packed_regs[32 * gw + l].dom().contains(
                (e.v_regs[i].id, h),
            ))
    } by {}
    lemma_epi_stmatrix_pack(
        hopper_vt_env(ctx),
        pre,
        (gw, pc),
        ctx.geo().arena_region,
        (e.v_regs, e.st_addr_r, rows),
    )
}

} // verus!
