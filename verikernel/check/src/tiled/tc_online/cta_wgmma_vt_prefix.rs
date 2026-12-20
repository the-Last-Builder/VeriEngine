//! Initial row and column arithmetic for one transpose strip.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_sym_sound::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_vt_addr::*;
use super::plan_pat::*;
use super::plan_types::*;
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

pub(super) proof fn lemma_vt_strip_prefix(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    s_loc: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        0 <= s_loc < tc_vt_spw(ctx.geo()),
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
        vt_strip_pc(ctx, s_loc) <= pre.threads[t].pc < vt_strip_pc(ctx, s_loc) + 7,
    ensures
        hopper_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
            post.threads[t],
            &ctx.p,
        ),
        post.threads[t].mem == pre.threads[t].mem && post.threads[t].rd == pre.threads[t].rd
            && post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p
            && post.ideal_regs[t] == pre.ideal_regs[t],
        forall|i: int, h: int|
            0 <= i < 4 && 0 <= h < 2 ==> (#[trigger] post.packed_regs[t].get(
                (ctx.plan.lp.lsc@[i].id, h),
            )) == pre.packed_regs[t].get((ctx.plan.lp.lsc@[i].id, h)),
        forall|id: u32|
            (id as int) < pre.threads[t].r.len() && id != ctx.plan.lp.lsc@[4].id && id
                != ctx.plan.lp.lsc@[5].id && id != ctx.plan.lp.lsc@[6].id && id
                != ctx.plan.lp.lsc@[7].id && id != ctx.plan.lp.lsc@[8].id && id
                != ctx.plan.lp.lsc@[9].id && id != ctx.plan.lp.lsc@[10].id && id
                != ctx.plan.lp.lsc@[12].id ==> post.threads[t].r[id as int]
                == pre.threads[t].r[id as int],
        tc_vt_strip_lane_ok(
            ctx,
            post.threads[t],
            tc_c_slot(ctx.geo().stages as nat, g.th[t].iter),
            t / 32,
            t % 32,
            s_loc,
        ),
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
    assert(v_base == ctx.v_slot_addr(cs, 0) + dh * 8192 && 0 <= v_base && v_base + 8192
        <= 4294967296);
    assert(v_base % 1024 == 0 && ctx.vt_base() % 1024 == 0 && ctx.vt_base() + (
    ctx.geo().feat_dim as int) * 128 <= 4294967296);
    lemma2_to64();
    let post = {
        let p = if pc == p0 {
            lemma_shl_iter_mul(strip, 4);
            lemma_small_mod((16 * strip) as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(
                &ctx.p,
                pre.threads[t],
                lsc[12],
                ctx.plan.regs.desc_k,
                16 * strip,
                (pc + 1) as nat,
            );
            lemma_exec_u32_alu(env, pre, t, lsc[12], 16 * strip)
        } else if pc == p0 + 1 {
            lemma_small_mod(dst_row as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(
                &ctx.p,
                pre.threads[t],
                lsc[6],
                ctx.plan.regs.desc_k,
                dst_row,
                (pc + 1) as nat,
            );
            lemma_exec_u32_alu(env, pre, t, lsc[6], dst_row)
        } else if pc == p0 + 2 {
            lemma_shr_iter_div(strip, 2);
            lemma_small_mod(dh as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(
                &ctx.p,
                pre.threads[t],
                lsc[12],
                ctx.plan.regs.desc_k,
                dh,
                (pc + 1) as nat,
            );
            lemma_exec_u32_alu(env, pre, t, lsc[12], dh)
        } else if pc == p0 + 3 {
            lemma_small_mod(v_base as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(
                &ctx.p,
                pre.threads[t],
                lsc[4],
                ctx.plan.regs.desc_k,
                v_base,
                (pc + 1) as nat,
            );
            lemma_exec_u32_alu(env, pre, t, lsc[4], v_base)
        } else if pc == p0 + 4 {
            let s32 = strip as u32;
            lemma_and_b32(s32, 3u32);
            assert((s32 & 3u32) == s32 % 4u32) by (bit_vector);
            lemma_hopper_wf_set_reg(
                &ctx.p,
                pre.threads[t],
                lsc[12],
                ctx.plan.regs.desc_k,
                strip % 4,
                (pc + 1) as nat,
            );
            lemma_exec_u32_alu(env, pre, t, lsc[12], strip % 4)
        } else if pc == p0 + 5 {
            lemma_shl_iter_mul(strip % 4, 5);
            lemma_small_mod(((strip % 4) * 32) as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(
                &ctx.p,
                pre.threads[t],
                lsc[12],
                ctx.plan.regs.desc_k,
                (strip % 4) * 32,
                (pc + 1) as nat,
            );
            lemma_exec_u32_alu(env, pre, t, lsc[12], (strip % 4) * 32)
        } else {
            lemma_small_mod(src_col as nat, 4294967296nat);
            lemma_hopper_wf_set_reg(
                &ctx.p,
                pre.threads[t],
                lsc[5],
                ctx.plan.regs.desc_k,
                src_col,
                (pc + 1) as nat,
            );
            lemma_exec_u32_alu(env, pre, t, lsc[5], src_col)
        };
        assert(spec_state_well_formed(p.threads[t]) && spec_state_reg_counts_match(
            p.threads[t],
            &ctx.p,
        ));
        p
    };
    post
}

} // verus!
