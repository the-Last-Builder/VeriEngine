//! Address arithmetic and single-thread staging steps before a warp store.
use super::cta_ctx::*;
use super::cta_epi_fence::*;
use super::cta_epi_frame::*;
use super::cta_epi_inv::*;
use super::cta_epi_norm::*;
use super::cta_epi_pack::*;
use super::cta_epi_persist::*;
use super::cta_epi_plan::*;
use super::cta_epi_st_plan::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_th::*;
use super::cta_mma_swz::*;
use super::cta_sym_aux::*;
use super::cta_tma_tiles::*;
use super::plan_epi::*;
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// The final add may reuse the column register. The preceding five steps
/// write only the linear offset and the swizzle scratch register.
proof fn lemma_epi_keep_col(
    env: CtaStepEnv,
    pre: CtaState,
    post: CtaState,
    t: int,
    sw: int,
    rs: [Reg32; 6],
)
    requires
        env.step_single(pre, post, t),
        0 <= t < pre.threads.len(),
        swizzled_xor128b_at(env.lines, sw, rs[0], rs[1], rs[2], rs[3], rs[4], rs[5]),
        sw <= pre.threads[t].pc < sw + 5,
        rs[5].id != rs[1].id,
        rs[5].id != rs[2].id,
    ensures
        spec_current_r(post.threads[t], rs[5]) == spec_current_r(pre.threads[t], rs[5]),
{
    reveal(cta_step_single_thread);
    let pc = pre.threads[t].pc;
    assert(pc == sw || pc == sw + 1 || pc == sw + 2 || pc == sw + 3 || pc == sw + 4);
}

proof fn lemma_epi_swizzle_next(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.pending_wgmmas.len() == 0,
        ctx.plan.pcs.epi_st_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.epi_fence_pc as nat,
        !epi_pc_is_warp(ctx, pre.threads[t].pc),
        epi_st_swz(ctx, epi_st_ord(ctx, pre.threads[t].pc)) <= pre.threads[t].pc,
    ensures
        epi_st_result(ctx, pre, post, g, g, t),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(cvt_rn_bf16_f32);
    hide(cvt_rn_bf16x2_f32);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(epi_st_half_valid);
    hide(swizzled_xor128b_at);
    hide(tc_th_loop_ok);
    hide(epi_bytes);
    hide(epi_queue);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_st_plan(ctx);

    let pc = pre.threads[t].pc;
    lemma_epi_st_decode(ctx, pc);
    let env = tc_step_env(ctx);
    let regs = ctx.plan.regs;
    let epi = ctx.plan.epi;
    let ord = epi_st_ord(ctx, pc);
    let dh = ord / 4;
    let chunk = ord % 4;
    let sub = epi_st_sub(ctx, pc);
    let sw = epi_st_swz(ctx, ord);
    let wg = ctx.t_wg(t);
    let lane = ctx.t_lane(t);
    let col = chunk * 32 + (lane / 16) * 16;
    let row = ctx.t_warp(t) * 16 + lane % 16;
    let base = ctx.q_tile_addr(wg, dh);
    lemma_q_tile_geom(ctx, wg, dh);
    reveal(tc_inv_shapes);
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_epi_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
    }
    assert(tc_epi_st_ok(ctx, pre, g, t)) by {
        reveal(tc_epi_local_inv);
    }
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, t, ctx.lines()[pc as int]->Inst_inst));
    assert(epi_st_ord(ctx, pc + 1) == ord && epi_st_sub(ctx, pc + 1) == sub + 1);
    let br = if dh == 0 {
        regs.q_wg_smem
    } else {
        epi.blk_r
    };
    let cr = if chunk == 0 {
        regs.col_lane
    } else {
        epi.col_r
    };
    assert(spec_current_r(pre.threads[t], br) == Ok(base) && spec_current_r(pre.threads[t], cr)
        == Ok(col));
    let post = lemma_mma_swz_step(
        env,
        pre,
        t,
        sw,
        [epi.st_addr_r, epi.lin_r, epi.swz_r, br, epi.warp_row_r, cr],
        (base, row, col, 64),
    );
    assert forall|i: int| 0 <= i < 4 implies #[trigger] epi_pack(ctx, post, g, t, ord, i) by {
        assert(epi_pack(ctx, pre, g, t, ord, i));
        assert(post.threads[t].r[epi.v_regs[i].id as int]
            == pre.threads[t].r[epi.v_regs[i].id as int]);
        assert(post.packed_regs[t].get((epi.v_regs[i].id, 0int)) == pre.packed_regs[t].get(
            (epi.v_regs[i].id, 0int),
        ));
        assert(post.packed_regs[t].get((epi.v_regs[i].id, 1int)) == pre.packed_regs[t].get(
            (epi.v_regs[i].id, 1int),
        ));
    }
    if pc < sw + 5 {
        lemma_epi_keep_col(
            env,
            pre,
            post,
            t,
            sw,
            [epi.st_addr_r, epi.lin_r, epi.swz_r, br, epi.warp_row_r, cr],
        );
        assert(spec_current_r(post.threads[t], cr) == Ok(col));
    }
    if dh == 1 {
        assert(spec_current_r(post.threads[t], br) == Ok(base));
    }
    assert forall|r: Reg32| persist_r_ids(&regs).contains(r.id) implies #[trigger] spec_current_r(
        post.threads[t],
        r,
    ) == spec_current_r(pre.threads[t], r) by {
        if r.id < pre.threads[t].r.len() {
            assert(post.threads[t].r[r.id as int] == pre.threads[t].r[r.id as int]);
        }
    }
    assert(epi_regs(ctx, pre, post, t));
    assert(tc_epi_st_ok(ctx, post, g, t));
    post
}

proof fn lemma_epi_address_next(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.pending_wgmmas.len() == 0,
        ctx.plan.pcs.epi_st_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.epi_fence_pc as nat,
        !epi_pc_is_warp(ctx, pre.threads[t].pc),
        epi_st_sub(ctx, pre.threads[t].pc) == -1 || (epi_st_sub(ctx, pre.threads[t].pc) == 4
            && epi_st_ord(ctx, pre.threads[t].pc) % 4 > 0),
    ensures
        epi_st_result(ctx, pre, post, g, g, t),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(cvt_rn_bf16_f32);
    hide(cvt_rn_bf16x2_f32);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(epi_st_half_valid);
    hide(swizzled_xor128b_at);
    hide(tc_th_loop_ok);
    hide(epi_bytes);
    hide(epi_queue);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_st_plan(ctx);

    let pc = pre.threads[t].pc;
    lemma_epi_st_decode(ctx, pc);
    let env = tc_step_env(ctx);
    let regs = ctx.plan.regs;
    let epi = ctx.plan.epi;
    let ord = epi_st_ord(ctx, pc);
    let dh = ord / 4;
    let chunk = ord % 4;
    let sub = epi_st_sub(ctx, pc);
    let wg = ctx.t_wg(t);
    let lane = ctx.t_lane(t);
    let col = chunk * 32 + (lane / 16) * 16;
    let base = ctx.q_tile_addr(wg, dh);
    lemma_q_tile_geom(ctx, wg, dh);
    reveal(tc_inv_shapes);
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_epi_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
    }
    assert(tc_epi_st_ok(ctx, pre, g, t)) by {
        reveal(tc_epi_local_inv);
    }
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, t, ctx.lines()[pc as int]->Inst_inst));
    assert(epi_st_ord(ctx, pc + 1) == ord && epi_st_sub(ctx, pc + 1) == sub + 1);
    let post = if sub == -1 {
        assert(dh == 1);
        assert(base == ctx.q_wg_smem_base(wg) + 8192);
        lemma_small_mod(base as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, epi.blk_r, base)
    } else {
        lemma_small_mod(col as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, epi.col_r, col)
    };
    assert forall|i: int| 0 <= i < 4 && i < sub + 1 implies #[trigger] epi_pack(
        ctx,
        post,
        g,
        t,
        ord,
        i,
    ) by {
        assert(epi_pack(ctx, pre, g, t, ord, i));
        assert(epi.v_regs[i].id != epi.col_r.id);
    }
    assert(tc_epi_st_ok(ctx, post, g, t));
    post
}

pub proof fn lemma_epi_st_next(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.pending_wgmmas.len() == 0,
        ctx.plan.pcs.epi_st_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.epi_fence_pc as nat,
        !epi_pc_is_warp(ctx, pre.threads[t].pc),
    ensures
        ({
            let (post, g2) = res;
            &&& tc_step_env(ctx).step_single(pre, post, t)
            &&& (forall|p: CtaState| #[trigger]
                tc_step_env(ctx).step_single(pre, p, t) ==> p == post)
            &&& cta_nonbranch_frame(pre, post, t)
            &&& post.threads[t].pc == pre.threads[t].pc + 1
            &&& tc_cta_inv(ctx, post, g2) && tc_epi_local_inv(ctx, post, g2)
            &&& g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi
                && g2.row_scores == g.row_scores
            &&& (forall|u: int|
                0 <= u < ctx.n_threads() && u != t ==> #[trigger] g2.th[u] == g.th[u])
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(cvt_rn_bf16_f32);
    hide(cvt_rn_bf16x2_f32);
    hide(tc_out_bf16_ok);
    hide(tc_out_ideal);
    hide(swizzled_xor128b_at);
    hide(tc_epi_st_ok);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    let pc = pre.threads[t].pc;
    lemma_epi_st_decode(ctx, pc);
    let ord = epi_st_ord(ctx, pc);
    let sub = epi_st_sub(ctx, pc);
    let (post, g2) = if 0 <= sub < 4 {
        lemma_epi_pack_next(ctx, pre, g, t)
    } else if pc < epi_st_swz(ctx, ord) {
        (lemma_epi_address_next(ctx, pre, g, t), g)
    } else {
        (lemma_epi_swizzle_next(ctx, pre, g, t), g)
    };
    assert(epi_st_result(ctx, pre, post, g, g2, t));
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_epi_ok(ctx, pre, g, t));
    assert(tc_th_epi_ok(ctx, post, g2, t));
    lemma_epi_persist(ctx, pre, post, g, g2, t);
    lemma_epi_norm_frame(ctx, pre, post, g, g2, t);
    (post, g2)
}

pub proof fn lemma_epi_st_single_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.pending_wgmmas.len() == 0,
        ctx.plan.pcs.epi_st_pc as nat <= pre.threads[t].pc <= ctx.plan.pcs.epi_fence_pc as nat,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g2) && tc_epi_local_inv(ctx, post, g2),
        post.threads[t].pc == pre.threads[t].pc + 1,
        g2.epi == (if pre.threads[t].pc == ctx.plan.pcs.epi_fence_pc as nat {
            TcEpiGhost { fenced: g.epi.fenced.update(t, true), ..g.epi }
        } else {
            g.epi
        }),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.row_scores
            == g.row_scores,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> #[trigger] g2.th[u] == g.th[u],
{
    if pre.threads[t].pc == ctx.plan.pcs.epi_fence_pc as nat {
        let (p, g2) = lemma_epi_fence_next(ctx, pre, g, t);
        assert(p == post);
        return g2;
    }
    if epi_pc_is_warp(ctx, pre.threads[t].pc) {
        lemma_epi_st_decode(ctx, pre.threads[t].pc);
        reveal(cta_step_single_thread);
        assert(false);
    }
    let (p, g2) = lemma_epi_st_next(ctx, pre, g, t);
    assert(p == post);
    g2
}

} // verus!
