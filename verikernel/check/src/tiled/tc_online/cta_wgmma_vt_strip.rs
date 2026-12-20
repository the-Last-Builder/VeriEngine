//! Execution of the per-strip address calculations.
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
use super::cta_wgmma_vt_addr::*;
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

proof fn lemma_vt_strip_prefix(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    s_loc: int,
) -> (post: CtaState)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        0 <= s_loc < tc_vt_spw(ctx.geo()),
        tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
        vt_strip_pc(ctx, s_loc) <= pre.threads[t].pc < vt_strip_pc(ctx, s_loc) + 7,
    ensures
        hopper_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(post.threads[t], &ctx.p),
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].rd == pre.threads[t].rd
            && post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p
            && post.ideal_regs[t] == pre.ideal_regs[t],
        forall|i: int, h: int| 0 <= i < 4 && 0 <= h < 2 ==>
            (#[trigger] post.packed_regs[t].get((ctx.plan.lp.lsc@[i].id, h)))
                == pre.packed_regs[t].get((ctx.plan.lp.lsc@[i].id, h)),
        forall|id: u32| (id as int) < pre.threads[t].r.len()
            && id != ctx.plan.lp.lsc@[4].id && id != ctx.plan.lp.lsc@[5].id && id != ctx.plan.lp.lsc@[6].id
            && id != ctx.plan.lp.lsc@[7].id && id != ctx.plan.lp.lsc@[8].id && id != ctx.plan.lp.lsc@[9].id
            && id != ctx.plan.lp.lsc@[10].id && id != ctx.plan.lp.lsc@[12].id
            ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
        tc_vt_strip_lane_ok(ctx, post.threads[t], tc_c_slot(ctx.geo().stages as nat, g.th[t].iter), t / 32, t % 32, s_loc),
{
    hide(tma_swizzle_addr);
    hide(swizzled_xor128b_at);
    hide(ldm4_at);
    hide(stm4_at);
    hide(spec_state_well_formed);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_vt_strip_plan(ctx, s_loc);
    lemma_vt_alu_proj(ctx, pre, g, t);
    let lp = &ctx.plan.lp;
    let lsc = lp.lsc@;
    let regs = &ctx.plan.regs;
    let spw = tc_vt_spw(ctx.geo());
    let gw = t / 32;
    let lane = t % 32;
    let strip = spw * gw + s_loc;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    let p0 = vt_strip_pc(ctx, s_loc);
    let pc = pre.threads[t].pc as int;
    let inst = ctx.lines()[pc]->Inst_inst;
    lemma_vt_strip_hazard(ctx, pre, g, t, s_loc);
    let env = hopper_step_env(ctx);
    let dh = strip / 4;
    let v_base = ctx.v_slot_addr(cs, dh);
    let dst_row = 16 * strip + (lane % 8) + (lane / 16) * 8;
    let src_col = (strip % 4) * 32 + (lane / 16) * 16;
    assert(0 <= strip < (ctx.geo().feat_dim / 16) as int && 0 <= dh < ctx.geo().d_halves as int);
    touch(ctx.k_slot_addr(cs, dh));
    assert(v_base == ctx.v_slot_addr(cs, 0) + dh * 8192 && 0 <= v_base && v_base + 8192 <= 4294967296);
    assert(v_base % 1024 == 0 && ctx.vt_base() % 1024 == 0 && ctx.vt_base() + (ctx.geo().feat_dim as int) * 128 <= 4294967296);
    lemma2_to64();
    let post = {
        let p = if pc == p0 {
            lemma_shl_iter_mul(strip, 4);
            lemma_small_mod((16 * strip) as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lsc[12], ctx.plan.regs.desc_k, 16 * strip, (pc + 1) as nat);
            lemma_exec_u32_alu(env, pre, t, lsc[12], 16 * strip)
        } else if pc == p0 + 1 {
            lemma_small_mod(dst_row as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lsc[6], ctx.plan.regs.desc_k, dst_row, (pc + 1) as nat);
            lemma_exec_u32_alu(env, pre, t, lsc[6], dst_row)
        } else if pc == p0 + 2 {
            lemma_shr_iter_div(strip, 2);
            lemma_small_mod(dh as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lsc[12], ctx.plan.regs.desc_k, dh, (pc + 1) as nat);
            lemma_exec_u32_alu(env, pre, t, lsc[12], dh)
        } else if pc == p0 + 3 {
            lemma_small_mod(v_base as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lsc[4], ctx.plan.regs.desc_k, v_base, (pc + 1) as nat);
            lemma_exec_u32_alu(env, pre, t, lsc[4], v_base)
        } else if pc == p0 + 4 {
            let s32 = strip as u32;
            lemma_and_b32(s32, 3u32);
            assert((s32 & 3u32) == s32 % 4u32) by (bit_vector);
            lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lsc[12], ctx.plan.regs.desc_k, strip % 4, (pc + 1) as nat);
            lemma_exec_u32_alu(env, pre, t, lsc[12], strip % 4)
        } else if pc == p0 + 5 {
            lemma_shl_iter_mul(strip % 4, 5);
            lemma_small_mod(((strip % 4) * 32) as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lsc[12], ctx.plan.regs.desc_k, (strip % 4) * 32, (pc + 1) as nat);
            lemma_exec_u32_alu(env, pre, t, lsc[12], (strip % 4) * 32)
        } else {
            lemma_small_mod(src_col as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lsc[5], ctx.plan.regs.desc_k, src_col, (pc + 1) as nat);
            lemma_exec_u32_alu(env, pre, t, lsc[5], src_col)
        };
        assert(spec_state_well_formed(p.threads[t]) && spec_state_reg_counts_match(p.threads[t], &ctx.p));
        p
    };
    post
}

proof fn lemma_swz_initial(th: ThreadState, regs: [Reg32; 3], base: int, row: int, col: int)
    ensures swz_step_ok(th, regs[0], regs[1], regs[2], base, row, col, 0),
{}

/// Both the index adds and the swizzle steps preserve the loaded registers.
spec fn vt_tile_alu_result(
    ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int, iter: nat, pos: (int, int),
) -> bool {
    let (s_loc, j) = pos;
    &&& (hopper_step_env(ctx).step_single(pre, post, t))
    &&& (forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == post)
    &&& (cta_nonbranch_frame(pre, post, t))
    &&& (post.threads[t].pc == pre.threads[t].pc + 1)
    &&& (spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(post.threads[t], &ctx.p))
    &&& (post.threads[t].mem == pre.threads[t].mem && post.threads[t].rd == pre.threads[t].rd
        && post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p
        && post.ideal_regs[t] == pre.ideal_regs[t])
    &&& (forall|i: int, h: int| 0 <= i < 4 && 0 <= h < 2 ==>
        (#[trigger] post.packed_regs[t].get((ctx.plan.lp.lsc@[i].id, h)))
            == pre.packed_regs[t].get((ctx.plan.lp.lsc@[i].id, h)))
    &&& (forall|id: u32| (id as int) < pre.threads[t].r.len()
        && id != ctx.plan.lp.lsc@[7].id && id != ctx.plan.lp.lsc@[8].id && id != ctx.plan.lp.lsc@[9].id
        && id != ctx.plan.lp.lsc@[10].id && id != ctx.plan.lp.lsc@[12].id
        ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int])
    &&& {
        let lsc = ctx.plan.lp.lsc@;
        let pc = pre.threads[t].pc as int;
        let strip = tc_vt_spw(ctx.geo()) * (t / 32) + s_loc;
        let lane = t % 32;
        let v_base = ctx.v_slot_addr(tc_c_slot(ctx.geo().stages as nat, iter), strip / 4);
        let dst_row = 16 * strip + (lane % 8) + (lane / 16) * 8;
        let src_col = (strip % 4) * 32 + (lane / 16) * 16;
        let pj = vt_jtile_pc(ctx, s_loc, j);
        let swz0 = if j == 0 { pj } else { pj + 1 };
        let ld = vt_ld_pc(ctx, s_loc, j);
        let swz1 = if j == 0 { swz0 + 7 } else { swz0 + 8 };
        let stp = vt_st_pc(ctx, s_loc, j);
        let src_row = 16 * j + (lane % 16);
        let dst_col = 32 * j + ((lane / 8) % 2) * 16;
        &&& (j > 0 && swz0 <= pc + 1 <= ld ==> spec_current_r(post.threads[t], lsc[8]) == Ok(src_row))
        &&& (swz0 <= pc + 1 <= ld ==> swz_step_ok(post.threads[t], lsc[7], lsc[9], lsc[10], v_base, src_row, src_col, pc + 1 - swz0))
        &&& (j > 0 && swz1 <= pc + 1 <= stp ==> spec_current_r(post.threads[t], lsc[8]) == Ok(dst_col))
        &&& (swz1 <= pc + 1 <= stp ==> swz_step_ok(post.threads[t], lsc[7], lsc[9], lsc[10], ctx.vt_base(), dst_row, dst_col, pc + 1 - swz1))
    }
}

proof fn lemma_vt_tile_offset(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    s_loc: int,
    j: int,
) -> (post: CtaState)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        0 <= s_loc < tc_vt_spw(ctx.geo()),
        tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
        vt_strip_pc(ctx, s_loc) <= pre.threads[t].pc < vt_strip_pc(ctx, s_loc) + 69,
        0 <= j < 4, vt_jtile_pc(ctx, s_loc, j) <= pre.threads[t].pc <= vt_st_pc(ctx, s_loc, j),
        ({
            let pc = pre.threads[t].pc as int;
            let pj = vt_jtile_pc(ctx, s_loc, j);
            j > 0 && (pc == pj || pc == pj + 8)
        }),
    ensures vt_tile_alu_result(ctx, pre, post, t, g.th[t].iter, (s_loc, j)),
{
    hide(CtaStepEnv::step_single);
    hide(cta_nonbranch_frame);
    hide(swz_step_ok);
    hide(wgmma_reg_hazard_free);
    hide(swizzled_xor128b_at);
    hide(ldm4_at);
    hide(stm4_at);
    hide(spec_state_well_formed);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_vt_strip_plan(ctx, s_loc);
    lemma_vt_alu_proj(ctx, pre, g, t);
    let lp = &ctx.plan.lp;
    let lsc = lp.lsc@;
    let regs = &ctx.plan.regs;
    lemma_vt_strip_hazard(ctx, pre, g, t, s_loc);
    let pc = pre.threads[t].pc as int;
    let lane = t % 32;
    let src_row = 16 * j + lane % 16;
    let dst_col = 32 * j + ((lane / 8) % 2) * 16;
    let val = if pc == vt_jtile_pc(ctx, s_loc, j) { src_row } else { dst_col };
    touch(vt_jtile_off(j));
    lemma_small_mod(val as nat, 4294967296nat);
    lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], lsc[8], regs.desc_k, val, (pc + 1) as nat);
    let post = lemma_exec_u32_alu(hopper_step_env(ctx), pre, t, lsc[8], val);
    let strip = tc_vt_spw(ctx.geo()) * (t / 32) + s_loc;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    let v_base = ctx.v_slot_addr(cs, strip / 4);
    let dst_row = 16 * strip + (lane % 8) + (lane / 16) * 8;
    let src_col = (strip % 4) * 32 + (lane / 16) * 16;
    let tmp = [lsc[7], lsc[9], lsc[10]];
    lemma_swz_initial(post.threads[t], tmp, v_base, src_row, src_col);
    lemma_swz_initial(post.threads[t], tmp, ctx.vt_base(), dst_row, dst_col);
    post
}

proof fn lemma_vt_tile_swizzle(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    s_loc: int,
    j: int,
) -> (post: CtaState)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        0 <= s_loc < tc_vt_spw(ctx.geo()),
        tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
        vt_strip_pc(ctx, s_loc) <= pre.threads[t].pc < vt_strip_pc(ctx, s_loc) + 69,
        0 <= j < 4, vt_jtile_pc(ctx, s_loc, j) <= pre.threads[t].pc <= vt_st_pc(ctx, s_loc, j),
        !({
            let pc = pre.threads[t].pc as int;
            let pj = vt_jtile_pc(ctx, s_loc, j);
            j > 0 && (pc == pj || pc == pj + 8)
        }),
    ensures vt_tile_alu_result(ctx, pre, post, t, g.th[t].iter, (s_loc, j)),
{
    hide(CtaStepEnv::step_single);
    hide(cta_nonbranch_frame);
    hide(swz_step_ok);
    hide(wgmma_reg_hazard_free);
    hide(tma_swizzle_addr);
    hide(swizzled_xor128b_at);
    hide(ldm4_at);
    hide(stm4_at);
    hide(spec_state_well_formed);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_vt_strip_plan(ctx, s_loc);
    lemma_vt_alu_proj(ctx, pre, g, t);
    let lp = &ctx.plan.lp;
    let lsc = lp.lsc@;
    let regs = &ctx.plan.regs;
    let spw = tc_vt_spw(ctx.geo());
    let gw = t / 32;
    let lane = t % 32;
    let strip = spw * gw + s_loc;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    let pc = pre.threads[t].pc as int;
    lemma_vt_strip_hazard(ctx, pre, g, t, s_loc);
    let env = hopper_step_env(ctx);
    let dh = strip / 4;
    let v_base = ctx.v_slot_addr(cs, dh);
    let dst_row = 16 * strip + (lane % 8) + (lane / 16) * 8;
    let src_col = (strip % 4) * 32 + (lane / 16) * 16;
    assert(0 <= strip < (ctx.geo().feat_dim / 16) as int && 0 <= dh < ctx.geo().d_halves as int);
    touch(ctx.k_slot_addr(cs, dh));
    assert(v_base == ctx.v_slot_addr(cs, 0) + dh * 8192 && 0 <= v_base && v_base + 8192 <= 4294967296);
    assert(v_base % 1024 == 0 && ctx.vt_base() % 1024 == 0 && ctx.vt_base() + (ctx.geo().feat_dim as int) * 128 <= 4294967296);
    lemma2_to64();
    touch(vt_jtile_pc(ctx, s_loc, j));
    let post = {
        let pj = vt_jtile_pc(ctx, s_loc, j);
        let swz0 = if j == 0 { pj } else { pj + 1 };
        let ld = vt_ld_pc(ctx, s_loc, j);
        let swz1 = if j == 0 { swz0 + 7 } else { swz0 + 8 };
        let src_row = 16 * j + (lane % 16);
        let dst_col = 32 * j + ((lane / 8) % 2) * 16;
        touch(vt_jtile_off(j));
        assert(pc != ld && pc != vt_st_pc(ctx, s_loc, j));
        if swz0 <= pc < swz0 + 6 {
            let sr = if j == 0 { regs.lane_lo16 } else { lsc[8] };
            lemma_tma_tile_swizzle_match(SwizzleKind::Xor128B, v_base, src_row, src_col, 64, 128);
            lemma_xor128b_base_add(v_base, src_row * 128 + src_col);
            lemma_hopper_swz_step(env, pre, t, swz0, [lsc[7], lsc[9], lsc[10], lsc[4], sr, lsc[5]], (v_base, src_row, src_col))
        } else {
            let dc = if j == 0 { regs.dst_col_lane->Some_0 } else { lsc[8] };
            lemma_tma_tile_swizzle_match(SwizzleKind::Xor128B, ctx.vt_base(), dst_row, dst_col, ctx.geo().feat_dim as int, 128);
            lemma_xor128b_base_add(ctx.vt_base(), dst_row * 128 + dst_col);
            lemma_hopper_swz_step(env, pre, t, swz1, [lsc[7], lsc[9], lsc[10], lsc[13], lsc[6], dc], (ctx.vt_base(), dst_row, dst_col))
        }
    };
    post
}

pub(super) proof fn lemma_vt_strip_alu_exec(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    s_loc: int,
) -> (post: CtaState)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        0 <= s_loc < tc_vt_spw(ctx.geo()),
        tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
        vt_strip_pc(ctx, s_loc) <= pre.threads[t].pc < vt_strip_pc(ctx, s_loc) + 69,
    ensures
        hopper_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(post.threads[t], &ctx.p),
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].rd == pre.threads[t].rd
            && post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p
            && post.ideal_regs[t] == pre.ideal_regs[t],
        forall|i: int, h: int| 0 <= i < 4 && 0 <= h < 2 ==>
            (#[trigger] post.packed_regs[t].get((ctx.plan.lp.lsc@[i].id, h)))
                == pre.packed_regs[t].get((ctx.plan.lp.lsc@[i].id, h)),
        forall|id: u32| (id as int) < pre.threads[t].r.len()
            && id != ctx.plan.lp.lsc@[4].id && id != ctx.plan.lp.lsc@[5].id && id != ctx.plan.lp.lsc@[6].id
            && id != ctx.plan.lp.lsc@[7].id && id != ctx.plan.lp.lsc@[8].id && id != ctx.plan.lp.lsc@[9].id
            && id != ctx.plan.lp.lsc@[10].id && id != ctx.plan.lp.lsc@[12].id
            ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
        tc_vt_strip_lane_ok(ctx, post.threads[t], tc_c_slot(ctx.geo().stages as nat, g.th[t].iter), t / 32, t % 32, s_loc),
{
    hide(CtaStepEnv::step_single);
    hide(cta_nonbranch_frame);
    hide(swz_step_ok);
    hide(tma_swizzle_addr);
    hide(spec_state_well_formed);
    lemma_hopper_ctx_basics(ctx);
    lemma_vt_alu_proj(ctx, pre, g, t);
    let lp = &ctx.plan.lp;
    let lsc = lp.lsc@;
    let regs = &ctx.plan.regs;
    let spw = tc_vt_spw(ctx.geo());
    let gw = t / 32;
    let lane = t % 32;
    let strip = spw * gw + s_loc;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    let p0 = vt_strip_pc(ctx, s_loc);
    let pc = pre.threads[t].pc as int;
    let inst = ctx.lines()[pc]->Inst_inst;
    let dh = strip / 4;
    let v_base = ctx.v_slot_addr(cs, dh);
    let dst_row = 16 * strip + (lane % 8) + (lane / 16) * 8;
    let src_col = (strip % 4) * 32 + (lane / 16) * 16;
    if pc < p0 + 7 {
        return lemma_vt_strip_prefix(ctx, pre, g, t, s_loc);
    }
    let k: int = if pc < p0 + 21 { 0 } else if pc < p0 + 37 { 1 } else if pc < p0 + 53 { 2 } else { 3 };
    let pj = vt_jtile_pc(ctx, s_loc, k);
    let post = if k > 0 && (pc == pj || pc == pj + 8) {
        lemma_vt_tile_offset(ctx, pre, g, t, s_loc, k)
    } else {
        lemma_vt_tile_swizzle(ctx, pre, g, t, s_loc, k)
    };
    lemma_hopper_regs_disjoint(ctx);
    assert forall|i: int| 0 <= i < 16 && (i == 4 || i == 5 || i == 6 || i == 11) implies
        spec_current_r(post.threads[t], #[trigger] lsc[i]) == spec_current_r(pre.threads[t], lsc[i]) by {
        touch(lsc[i]);
        assert(post.threads[t].r[lsc[i].id as int] == pre.threads[t].r[lsc[i].id as int]);
    }
    assert(tc_vt_strip_lane_ok(ctx, post.threads[t], cs, gw, lane, s_loc)) by {
        assert forall|j: int| #![trigger vt_jtile_pc(ctx, s_loc, j)] 0 <= j < 4 implies {
            let pj = vt_jtile_pc(ctx, s_loc, j);
            let swz0 = if j == 0 { pj } else { pj + 1 };
            let ld = vt_ld_pc(ctx, s_loc, j);
            let swz1 = if j == 0 { swz0 + 7 } else { swz0 + 8 };
            let stp = vt_st_pc(ctx, s_loc, j);
            let src_row = 16 * j + (lane % 16);
            let dst_col = 32 * j + ((lane / 8) % 2) * 16;
            &&& (j > 0 && swz0 <= pc + 1 <= ld ==> spec_current_r(post.threads[t], lsc[8]) == Ok(src_row))
            &&& (swz0 <= pc + 1 <= ld ==> swz_step_ok(post.threads[t], lsc[7], lsc[9], lsc[10], v_base, src_row, src_col, pc + 1 - swz0))
            &&& (j > 0 && swz1 <= pc + 1 <= stp ==> spec_current_r(post.threads[t], lsc[8]) == Ok(dst_col))
            &&& (swz1 <= pc + 1 <= stp ==> swz_step_ok(post.threads[t], lsc[7], lsc[9], lsc[10], ctx.vt_base(), dst_row, dst_col, pc + 1 - swz1))
        } by {
            let pj = vt_jtile_pc(ctx, s_loc, j);
            let swz0 = if j == 0 { pj } else { pj + 1 };
            assert(swz0 <= pc + 1 <= vt_st_pc(ctx, s_loc, j) ==> j == k);
        }
    }
    post
}

} // verus!
