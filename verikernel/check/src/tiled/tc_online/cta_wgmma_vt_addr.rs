//! Hopper (`TcBackend::Wgmma`) single-thread ALU step proofs across the
//! cooperative `V -> V_T` transpose block `[vt_start_pc .. vt_fence_pc)`.
use super::cta_wgmma_vt_alu::*;
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_pat_sound::*;
use super::cta_sym_sound::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_spec::*;
use super::cta_wgmma_vt_strip::*;
use super::cta_wgmma_wg_util::*;
use super::plan_extract::*;
use super::plan_pat::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Unpack `wgmma_vt_block_valid` without exposing `tc_plan_valid` in callers.
pub proof fn lemma_extract_vt_valid(ctx: TcCtaCtx)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
    ensures
        wgmma_vt_block_valid(
            ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.lp,
            ctx.plan.pcs.after_s1_pc as int, ctx.plan.pcs.arrive_ce_pc as int,
        ),
{
    assert(tc_wgmma_loop_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.lp)) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
    }
    reveal(tc_wgmma_loop_valid);
}

pub(super) proof fn lemma_vt_strip_plan(ctx: TcCtaCtx, sl: int)
    requires ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= sl < tc_vt_spw(ctx.geo()),
    ensures
        vt_strip_valid(ctx.lines(), &ctx.plan.regs, ctx.plan.lp.lsc@,
            if tc_vt_spw(ctx.geo()) == 1 { ctx.plan.regs.gwarp->Some_0 } else { ctx.plan.lp.lsc@[11] },
            vt_strip_pc(ctx, sl)),
        vt_strip_pc(ctx, sl) + 69 <= ctx.plan.lp.vt_fence_pc < ctx.lines().len(),
        ctx.plan.lp.vt_start_pc < vt_strip_pc(ctx, sl),
{
    hide(vt_strip_valid);
    lemma_extract_vt_valid(ctx);
}

proof fn lemma_vt_matrix_epochs(ctx: TcCtaCtx, sl: int, j: int)
    requires ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= sl < tc_vt_spw(ctx.geo()), 0 <= j < 4,
    ensures
        ({
            let ld = vt_ld_pc(ctx, sl, j);
            let st = vt_st_pc(ctx, sl, j);
            &&& tc_vt_warp_epoch_of(ctx, ld as nat) == 2 * (4 * sl + j)
            &&& tc_vt_warp_epoch_of(ctx, st as nat) == 2 * (4 * sl + j) + 1
            &&& tc_vt_warp_epoch_of(ctx, (ld + 1) as nat) == 2 * (4 * sl + j) + 1
            &&& tc_vt_warp_epoch_of(ctx, (st + 1) as nat) == 2 * (4 * sl + j) + 2
        }),
{
    lemma_hopper_pcs_order(ctx);
    if sl == 0 {
        if j == 0 {} else if j == 1 {} else if j == 2 {} else {}
    } else {
        if j == 0 {} else if j == 1 {} else if j == 2 {} else {}
    }
}

/// Extract the actual register arrays. The plan compares their views.
pub proof fn lemma_vt_matrix_lines(ctx: TcCtaCtx, sl: int, j: int) -> (r: ([Reg32; 4], [Reg32; 4]))
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= sl < tc_vt_spw(ctx.geo()), 0 <= j < 4,
    ensures
        ({
            let lsc = ctx.plan.lp.lsc@;
            let ld = vt_ld_pc(ctx, sl, j);
            let st = vt_st_pc(ctx, sl, j);
            &&& (ctx.plan.lp.vt_start_pc as int) < ld < st < (ctx.plan.lp.vt_fence_pc as int) < ctx.lines().len()
            &&& ctx.lines()[ld] == (FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { dst_r4: r.0, addr_r: lsc[7], trans: false } })
            &&& ctx.lines()[st] == (FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { vals_r4: r.1, addr_r: lsc[7], trans: true } })
            &&& (forall|i: int| #![trigger r.0[i]] #![trigger r.1[i]] 0 <= i < 4 ==> r.0[i] == lsc[i] && r.1[i] == lsc[i])
            &&& tc_vt_warp_epoch_of(ctx, ld as nat) == 2 * (4 * sl + j)
            &&& tc_vt_warp_epoch_of(ctx, st as nat) == 2 * (4 * sl + j) + 1
            &&& tc_vt_warp_epoch_of(ctx, (ld + 1) as nat) == 2 * (4 * sl + j) + 1
            &&& tc_vt_warp_epoch_of(ctx, (st + 1) as nat) == 2 * (4 * sl + j) + 2
        }),
{
    hide(tc_vt_warp_epoch_of);
    hide(swizzled_xor128b_at);
    lemma_vt_matrix_epochs(ctx, sl, j);
    lemma_vt_strip_plan(ctx, sl);
    let lsc = ctx.plan.lp.lsc@;
    let vals = [lsc[0], lsc[1], lsc[2], lsc[3]];
    let ld = vt_ld_pc(ctx, sl, j);
    let st = vt_st_pc(ctx, sl, j);
    touch(vt_jtile_off(j));
    assert(ldm4_at(ctx.lines(), ld, vals, lsc[7], false));
    assert(stm4_at(ctx.lines(), st, lsc[7], vals, true));
    let a = ctx.lines()[ld]->Inst_inst->LdMatrixX4B16_dst_r4;
    let b = ctx.lines()[st]->Inst_inst->StMatrixX4B16_vals_r4;
    assert forall|i: int| #![trigger a[i]] #![trigger b[i]] 0 <= i < 4 implies a[i] == lsc[i] && b[i] == lsc[i] by {
        assert(a@[i] == vals@[i] && b@[i] == vals@[i]);
    }
    (a, b)
}

/// All threads in the transpose have the same iteration and a live Stage-1 group.
pub proof fn lemma_vt_active(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        ctx.plan.lp.vt_start_pc as nat <= pre.threads[t].pc <= ctx.plan.lp.vt_bar_post_pc as nat,
    ensures
        cta_state_shapes(pre, ctx.n_threads()), g.q_phase is Ready, !g.vt.ready,
        g.vt.iter < ctx.num_iters(), tc_hopper_vt_ok(ctx, pre, g),
        forall|u: int| 0 <= u < ctx.n_threads() ==>
            ctx.plan.lp.vt_start_pc as nat <= (#[trigger] pre.threads[u]).pc <= ctx.plan.lp.vt_bar_post_pc as nat
            && g.th[u].iter == g.vt.iter,
{
    hide(tc_hopper_wg_ok);
    hide(tc_vt_strip_lane_ok);
    hide(tc_vt_loaded_tile_ok);
    lemma_hopper_pcs_order(ctx);
    reveal(tc_wgmma_local_inv);
    assert(cta_state_shapes(pre, ctx.n_threads())) by { reveal(tc_inv_shapes); }
    assert(g.th[t].q_waited && g.th[t].iter < ctx.num_iters()) by {
        reveal(tc_inv_threads);
        assert(tc_th_loop_ok(ctx, pre, g, t));
    }
    assert(ctx.plan.lp.vt_start_pc as nat <= pre.threads[0].pc <= ctx.plan.lp.vt_bar_post_pc as nat);
}

pub proof fn lemma_vt_wg_frame(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_wgmma_local_inv(ctx, pre, g), g2.th == g.th,
        post.pending_wgmmas == pre.pending_wgmmas, post.next_wgmma_group == pre.next_wgmma_group,
        forall|t: int| 0 <= t < ctx.n_threads() ==>
            ctx.plan.pcs.after_s1_pc as nat <= (#[trigger] pre.threads[t]).pc <= ctx.plan.lp.wgmma_wait_s1_pc as nat
            && ctx.plan.pcs.after_s1_pc as nat <= post.threads[t].pc <= ctx.plan.lp.wgmma_wait_s1_pc as nat,
    ensures
        forall|wg: int| 0 <= wg < ctx.geo().n_wgs as int ==> #[trigger] tc_hopper_wg_ok(ctx, post, g2, wg),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    hide(tc_hopper_global_ok);
    hide(tc_hopper_vt_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    reveal(tc_wgmma_local_inv);
    assert forall|wg: int| 0 <= wg < ctx.geo().n_wgs as int implies #[trigger] tc_hopper_wg_ok(ctx, post, g2, wg) by {
        let leader = 128 * wg;
        let iter = g.th[leader].iter;
        let wgc = tc_wgmma_ops_per_iter(ctx.geo());
        let ns = (4 * ctx.geo().d_halves) as nat;
        assert(tc_hopper_wg_ok(ctx, pre, g, wg));
        touch(pre.threads[leader + 0]);
        assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int)) by (nonlinear_arith);
        lemma_mod_multiples_vanish(iter as int, (ns + 2) as int, wgc as int);
        lemma_small_mod(ns + 2, wgc);
        assert(tc_hopper_s1_pending_ok(ctx, pre, g, wg, ns, true));
        assert(tc_hopper_s1_pending_ok(ctx, post, g2, wg, ns, true));
        assert forall|lt: int| #![trigger post.threads[leader + lt]] 0 <= lt < 128 implies {
            let pc = post.threads[leader + lt].pc;
            &&& ctx.plan.pcs.after_s1_pc as nat <= pc <= ctx.plan.lp.wgmma_wait_s1_pc as nat
            &&& tc_wg_epoch_of(ctx, g2.th[leader + lt].iter, pc) == tc_wg_epoch_of(ctx, iter, post.threads[leader].pc)
        } by { touch(pre.threads[leader + lt]); }
    }
}

/// Whether `pc` is a single-thread ALU instruction inside `[vt_start_pc .. vt_fence_pc)`.
pub open spec fn hopper_vt_alu_pc(ctx: TcCtaCtx, pc: nat) -> bool {
    let p = pc as int;
    let lp = &ctx.plan.lp;
    lp.vt_start_pc as int <= p < lp.vt_fence_pc as int
        && (forall|s_loc: int, j: int| 0 <= s_loc < tc_vt_spw(ctx.geo()) && 0 <= j < 4 ==>
            p != vt_ld_pc(ctx, s_loc, j) && p != vt_st_pc(ctx, s_loc, j))
}

/// Hazard-free 6-instruction `swizzled_xor128b_at` step (`pending_wgmmas` allowed).
pub proof fn lemma_hopper_swz_step(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    pc0: int,
    regs: [Reg32; 6],
    vals: (int, int, int),
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        swizzled_xor128b_at(env.lines, pc0, regs[0], regs[1], regs[2], regs[3], regs[4], regs[5]),
        pc0 <= pre.threads[t].pc < pc0 + 6,
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, env.lines[pre.threads[t].pc as int]->Inst_inst),
        regs[1].id != regs[2].id,
        (regs[0].id as int) < pre.threads[t].r.len(),
        (regs[1].id as int) < pre.threads[t].r.len(),
        (regs[2].id as int) < pre.threads[t].r.len(),
        spec_current_r(pre.threads[t], regs[3]) == Ok(vals.0),
        spec_current_r(pre.threads[t], regs[4]) == Ok(vals.1),
        spec_current_r(pre.threads[t], regs[5]) == Ok(vals.2),
        0 <= vals.0 && vals.0 % 1024 == 0,
        0 <= vals.1 * 128 + vals.2 < 1048576,
        vals.0 + tma_swizzle_addr(vals.1 * 128 + vals.2, SwizzleKind::Xor128B) < 4294967296,
        swz_step_ok(pre.threads[t], regs[0], regs[1], regs[2], vals.0, vals.1, vals.2, pre.threads[t].pc as int - pc0),
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].rd == pre.threads[t].rd
            && post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p
            && post.ideal_regs[t] == pre.ideal_regs[t],
        forall|k: (u32, int)| k.0 != regs[0].id && k.0 != regs[1].id && k.0 != regs[2].id ==>
            (#[trigger] post.packed_regs[t].get(k)) == pre.packed_regs[t].get(k),
        post.threads[t].r.len() == pre.threads[t].r.len(),
        post.threads[t].h == pre.threads[t].h,
        spec_state_well_formed(pre.threads[t]) ==> spec_state_well_formed(post.threads[t]),
        swz_step_ok(post.threads[t], regs[0], regs[1], regs[2], vals.0, vals.1, vals.2, post.threads[t].pc as int - pc0),
        forall|id: u32| (id as int) < pre.threads[t].r.len() && id != regs[0].id && id != regs[1].id && id != regs[2].id
            ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
{
    let k = pre.threads[t].pc as int - pc0;
    let off = vals.1 * 128 + vals.2;
    lemma2_to64();
    if k == 0 {
        lemma_small_mod(off as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[1], off)
    } else if k == 1 {
        lemma_shr_iter_div(off, 7);
        lemma_small_mod((off / 128) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[2], off / 128)
    } else if k == 2 {
        let u = (off / 128) as u32;
        lemma_and_b32(u, 7);
        lemma_and_mask_props(u);
        lemma_exec_u32_alu(env, pre, t, regs[2], (off / 128) % 8)
    } else if k == 3 {
        let m = (off / 128) % 8;
        lemma_shl_iter_mul(m, 4);
        lemma_small_mod((m * 16) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[2], m * 16)
    } else if k == 4 {
        let u = (off / 128) as u32;
        lemma_and_mask_props(u);
        lemma_xor_swizzle_eq(off, SwizzleKind::Xor128B);
        lemma_tma_swizzle_bound_128(off, SwizzleKind::Xor128B);
        lemma_exec_u32_alu(env, pre, t, regs[1], tma_swizzle_addr(off, SwizzleKind::Xor128B))
    } else {
        lemma_tma_swizzle_bound_128(off, SwizzleKind::Xor128B);
        lemma_xor128b_base_add(vals.0, off);
        let sw = tma_swizzle_addr(off, SwizzleKind::Xor128B);
        lemma_small_mod((vals.0 + sw) as nat, 4294967296nat);
        lemma_exec_u32_alu(env, pre, t, regs[0], vals.0 + sw)
    }
}

/// Scalar register/shape projection for a thread at a `hopper_vt_alu_pc`.
pub(super) proof fn lemma_vt_alu_proj(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
    ensures
        ({
            let th = pre.threads[t];
            let lp = &ctx.plan.lp;
            let lsc = lp.lsc@;
            let regs = &ctx.plan.regs;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
            let gw = t / 32;
            let lane = t % 32;
            &&& cta_state_shapes(pre, ctx.n_threads()) && spec_state_well_formed(th) && spec_state_reg_counts_match(th, &ctx.p)
            &&& g.th[t].iter == g.vt.iter && g.th[t].iter < ctx.num_iters()
            &&& spec_current_r(th, regs.arena_base) == Ok(ctx.arena_base())
            &&& spec_current_r(th, regs.gwarp->Some_0) == Ok(gw)
            &&& spec_current_r(th, regs.dst_row_lane->Some_0) == Ok((lane % 8) + (lane / 16) * 8)
            &&& spec_current_r(th, regs.dst_col_lane->Some_0) == Ok(((lane / 8) % 2) * 16)
            &&& spec_current_r(th, regs.lane_lo16) == Ok(lane % 16)
            &&& spec_current_r(th, regs.col_lane) == Ok((lane / 16) * 16)
            &&& spec_current_r(th, lsc[14]) == Ok(ctx.v_slot_addr(cs, 0))
            &&& (th.pc > lp.vt_start_pc as nat ==> spec_current_r(th, lsc[13]) == Ok(ctx.vt_base()))
            &&& (tc_vt_spw(ctx.geo()) == 2 && th.pc as int == (lp.vt_start_pc as int) + 72 ==> spec_current_r(th, lsc[11]) == Ok(2 * gw))
            &&& tc_vt_strip_lane_ok(ctx, th, cs, gw, lane, 0)
            &&& (tc_vt_spw(ctx.geo()) == 2 ==> tc_vt_strip_lane_ok(ctx, th, cs, gw, lane, 1))
        }),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_hopper_regs_disjoint(ctx);
    assert(cta_state_shapes(pre, ctx.n_threads()) && spec_state_well_formed(pre.threads[t])
        && spec_state_reg_counts_match(pre.threads[t], &ctx.p)) by {
        reveal(tc_inv_shapes);
        touch(pre.threads[t]);
    }
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc >= ctx.plan.pcs.loop_hdr_pc as nat && pre.threads[t].pc < ctx.plan.pcs.loop_exit_pc as nat);
    }
    assert(tc_hopper_vt_ok(ctx, pre, g)) by { reveal(tc_wgmma_local_inv); }
    assert(pre.threads[0].pc >= ctx.plan.lp.vt_start_pc as nat && pre.threads[0].pc <= ctx.plan.lp.vt_bar_post_pc as nat) by {
        assert(pre.threads[t].pc >= ctx.plan.lp.vt_start_pc as nat && pre.threads[t].pc <= ctx.plan.lp.vt_bar_post_pc as nat);
    }
}

/// Complete single-thread ALU step across `[vt_start_pc .. vt_fence_pc)`:
/// deterministic execution + full `tc_cta_inv && tc_wgmma_local_inv` preservation.
pub proof fn lemma_hopper_vt_alu_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post: CtaState)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
    ensures
        hopper_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        tc_cta_inv(ctx, post, g),
        tc_wgmma_local_inv(ctx, post, g),
{
    hide(CtaStepEnv::step_single);
    hide(cta_nonbranch_frame);
    hide(tc_vt_strip_lane_ok);
    hide(spec_state_well_formed);
    let post = lemma_vt_alu_exec(ctx, pre, g, t);
    lemma_vt_alu_frame(ctx, pre, post, g, t);
    lemma_vt_alu_local(ctx, pre, post, g, t);
    post
}

proof fn lemma_vt_swizzle_hazard(lines: Seq<FlatPtxLine>, p: int, regs: [Reg32; 6], pc: int)
    requires
        swizzled_xor128b_at(lines, p, regs[0], regs[1], regs[2], regs[3], regs[4], regs[5]),
        p <= pc < p + 6,
    ensures
        forall|id: u32| !#[trigger] inst_touches_f(lines[pc]->Inst_inst, id),
{
    if pc == p {} else if pc == p+1 {} else if pc == p+2 {} else if pc == p+3 {} else if pc == p+4 {} else {}
}

/// Address arithmetic accesses no pending floating-point register.
pub(super) proof fn lemma_vt_strip_hazard(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    s_loc: int,
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        0 <= s_loc < tc_vt_spw(ctx.geo()),
        tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
        vt_strip_pc(ctx, s_loc) <= pre.threads[t].pc < vt_strip_pc(ctx, s_loc) + 69,
    ensures
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, ctx.lines()[pre.threads[t].pc as int]->Inst_inst),
{
    hide(swizzled_xor128b_at);
    hide(ldm4_at);
    hide(stm4_at);
    lemma_hopper_pcs_order(ctx);
    lemma_vt_strip_plan(ctx, s_loc);
    reveal(tc_inv_shapes);
    let pc = pre.threads[t].pc as int;
    let p0 = vt_strip_pc(ctx, s_loc);
    let inst = ctx.lines()[pc]->Inst_inst;
    let lsc = ctx.plan.lp.lsc@;
    let regs = &ctx.plan.regs;
    if pc < p0 + 7 {
        assert forall|id: u32| !#[trigger] inst_touches_f(inst, id) by {
            if pc == p0 {} else if pc == p0 + 1 {} else if pc == p0 + 2 {} else if pc == p0 + 3 {}
            else if pc == p0 + 4 {} else if pc == p0 + 5 {} else {}
        }
    } else {
        let j: int = if pc < p0 + 21 { 0 } else if pc < p0 + 37 { 1 } else if pc < p0 + 53 { 2 } else { 3 };
        let pj = vt_jtile_pc(ctx, s_loc, j);
        let swz0 = if j == 0 { pj } else { pj + 1 };
        let swz1 = if j == 0 { swz0 + 7 } else { swz0 + 8 };
        touch(vt_jtile_off(j));
        assert(pc != vt_ld_pc(ctx, s_loc, j) && pc != vt_st_pc(ctx, s_loc, j));
        if swz0 <= pc < swz0 + 6 {
            let sr = if j == 0 { regs.lane_lo16 } else { lsc[8] };
            lemma_vt_swizzle_hazard(ctx.lines(), swz0, [lsc[7],lsc[9],lsc[10],lsc[4],sr,lsc[5]], pc);
        } else if swz1 <= pc < swz1 + 6 {
            let dc = if j == 0 { regs.dst_col_lane->Some_0 } else { lsc[8] };
            lemma_vt_swizzle_hazard(ctx.lines(), swz1, [lsc[7],lsc[9],lsc[10],lsc[13],lsc[6],dc], pc);
        } else {
            assert(j > 0 && (pc == pj || pc == swz0 + 7));
            assert forall|id: u32| !#[trigger] inst_touches_f(inst, id) by {}
        }
    }
    lemma_hopper_hazard_free_u32_u64(ctx, pre, g, t, inst);
}

} // verus!
