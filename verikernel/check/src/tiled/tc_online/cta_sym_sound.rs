//! Single-step soundness of `tc_sym_step_spec` over `cta_exec_ctrl`/`cta_exec_f32`.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_exec_f32::*;
pub use super::cta_sym_aux::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

proof fn lemma_sym_step_shr(
    ctx: TcCtaCtx,
    pre: CtaState,
    t: int,
    sf: TcSymView,
    sf_next: TcSymView,
) -> (post: CtaState)
    requires
        ctx.wf(),
        cta_state_shapes(pre, ctx.n_threads()),
        0 <= t < ctx.n_threads(),
        pre.threads[t].pc < ctx.lines().len(),
        ctx.lines()[pre.threads[t].pc as int] is Inst,
        ctx.lines()[pre.threads[t].pc as int]->Inst_inst is ShrU32,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
        ),
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf,
            pre.threads[t],
            pre.ideal_regs[t],
        ),
        tc_sym_step_spec(ctx.geo(), sf, ctx.lines()[pre.threads[t].pc as int]->Inst_inst) == Some(
            sf_next,
        ),
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf_next,
            post.threads[t],
            post.ideal_regs[t],
        ),
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    let g = ctx.geo();
    let tc = ctx.members()[t];
    let th = pre.threads[t];
    let inst = ctx.lines()[th.pc as int]->Inst_inst;
    let env = tc_step_env(ctx);
    lemma2_to64();
    match inst {
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            let aval = lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], src_r);
            let val = spec_shr_u32(aval, shift);
            lemma_shr_iter_div(aval, shift as nat);
            lemma_pow2_pos(shift as nat);
            lemma_small_mod((aval / (pow2(shift as nat) as int)) as nat, 4294967296nat);
            let post = lemma_exec_u32_alu(env, pre, t, dst_r, val);
            let v_sym = sf_next.r[dst_r.id as int];
            let wg_id = (tc.coords.tid_x as int) / 128;
            assert(wg_id == 0 || (g.n_wgs == 2 && wg_id == 1));
            assert(eval_tc_u32(g, &ctx.l, ctx.place(), tc, v_sym) == Some(val));
            lemma_sym_upd_r(ctx, t, sf, pre, post, (dst_r, v_sym, val));
            post
        },
        _ => {
            assert(false);
            pre
        },
    }
}

proof fn lemma_sym_step_and(
    ctx: TcCtaCtx,
    pre: CtaState,
    t: int,
    sf: TcSymView,
    sf_next: TcSymView,
) -> (post: CtaState)
    requires
        ctx.wf(),
        cta_state_shapes(pre, ctx.n_threads()),
        0 <= t < ctx.n_threads(),
        pre.threads[t].pc < ctx.lines().len(),
        ctx.lines()[pre.threads[t].pc as int] is Inst,
        ctx.lines()[pre.threads[t].pc as int]->Inst_inst is AndB32,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
        ),
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf,
            pre.threads[t],
            pre.ideal_regs[t],
        ),
        tc_sym_step_spec(ctx.geo(), sf, ctx.lines()[pre.threads[t].pc as int]->Inst_inst) == Some(
            sf_next,
        ),
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf_next,
            post.threads[t],
            post.ideal_regs[t],
        ),
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    let g = ctx.geo();
    let tc = ctx.members()[t];
    let th = pre.threads[t];
    let inst = ctx.lines()[th.pc as int]->Inst_inst;
    let env = tc_step_env(ctx);
    match inst {
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            let aval = lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], src_r);
            let u = aval as u32;
            lemma_and_b32(u, mask);
            lemma_and_mask_props(u);
            assert((u & 127u32) == (u % 128u32) && (u & 1u32) == (u % 2u32)) by (bit_vector);
            let val = spec_and_b32(aval, mask);
            let post = lemma_exec_u32_alu(env, pre, t, dst_r, val);
            let v_sym = sf_next.r[dst_r.id as int];
            assert(eval_tc_u32(g, &ctx.l, ctx.place(), tc, v_sym) == Some(val));
            lemma_sym_upd_r(ctx, t, sf, pre, post, (dst_r, v_sym, val));
            post
        },
        _ => {
            assert(false);
            pre
        },
    }
}

proof fn lemma_sym_step_shl(
    ctx: TcCtaCtx,
    pre: CtaState,
    t: int,
    sf: TcSymView,
    sf_next: TcSymView,
) -> (post: CtaState)
    requires
        ctx.wf(),
        cta_state_shapes(pre, ctx.n_threads()),
        0 <= t < ctx.n_threads(),
        pre.threads[t].pc < ctx.lines().len(),
        ctx.lines()[pre.threads[t].pc as int] is Inst,
        ctx.lines()[pre.threads[t].pc as int]->Inst_inst is ShlB32,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
        ),
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf,
            pre.threads[t],
            pre.ideal_regs[t],
        ),
        tc_sym_step_spec(ctx.geo(), sf, ctx.lines()[pre.threads[t].pc as int]->Inst_inst) == Some(
            sf_next,
        ),
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf_next,
            post.threads[t],
            post.ideal_regs[t],
        ),
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    let g = ctx.geo();
    let tc = ctx.members()[t];
    let th = pre.threads[t];
    let inst = ctx.lines()[th.pc as int]->Inst_inst;
    let env = tc_step_env(ctx);
    lemma2_to64();
    match inst {
        KernelInst::ShlB32 { dst_r, src_r, shift } => {
            let aval = lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], src_r);
            assert(0 <= aval <= 3 && (shift == 1 || shift == 3 || shift == 4 || shift == 6));
            assert(pow2(shift as nat) <= 64);
            assert(aval * (pow2(shift as nat) as int) < 4294967296) by (nonlinear_arith)
                requires
                    0 <= aval <= 3,
                    pow2(shift as nat) <= 64,
            ;
            let val = spec_shl_b32(aval, shift);
            lemma_shl_iter_mul(aval, shift as nat);
            lemma_small_mod((aval * (pow2(shift as nat) as int)) as nat, 4294967296nat);
            let post = lemma_exec_u32_alu(env, pre, t, dst_r, val);
            let v_sym = sf_next.r[dst_r.id as int];
            assert(eval_tc_u32(g, &ctx.l, ctx.place(), tc, v_sym) == Some(val));
            lemma_sym_upd_r(ctx, t, sf, pre, post, (dst_r, v_sym, val));
            post
        },
        _ => {
            assert(false);
            pre
        },
    }
}

proof fn lemma_sym_step_arith(
    ctx: TcCtaCtx,
    pre: CtaState,
    t: int,
    sf: TcSymView,
    sf_next: TcSymView,
) -> (post: CtaState)
    requires
        ctx.wf(),
        cta_state_shapes(pre, ctx.n_threads()),
        0 <= t < ctx.n_threads(),
        pre.threads[t].pc < ctx.lines().len(),
        ctx.lines()[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
        ),
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf,
            pre.threads[t],
            pre.ideal_regs[t],
        ),
        tc_sym_step_spec(ctx.geo(), sf, ctx.lines()[pre.threads[t].pc as int]->Inst_inst) == Some(
            sf_next,
        ),
        match ctx.lines()[pre.threads[t].pc as int]->Inst_inst {
            KernelInst::SubU32 { .. }
            | KernelInst::MulLoU32 { .. }
            | KernelInst::AddU32 { .. }
            | KernelInst::MadLoU32 { .. }
            | KernelInst::SetpU32 { .. } => true,
            _ => false,
        },
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf_next,
            post.threads[t],
            post.ideal_regs[t],
        ),
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    let g = ctx.geo();
    let tc = ctx.members()[t];
    let th = pre.threads[t];
    let inst = ctx.lines()[th.pc as int]->Inst_inst;
    let env = tc_step_env(ctx);
    let wg_id = (tc.coords.tid_x as int) / 128;
    assert(wg_id == 0 || (g.n_wgs == 2 && wg_id == 1));
    assert(cta_q_tile(g, tc) == ctx.cta_q_tile() && cta_q_row0(g, tc) == ctx.q_cta_row0());
    assert(0 <= cta_q_row0(g, tc) < ctx.kv_limit() <= 4096);
    let rar = placement::general_binding(&ctx.l, ctx.place(), g.arena_region)->Some_0;
    assert(rar.base as int == ctx.arena_base());
    assert(wg_id * (g.q_wg_bytes as int) == (if wg_id == 0 {
        0
    } else {
        g.q_wg_bytes as int
    })) by (nonlinear_arith)
        requires
            wg_id == 0 || wg_id == 1,
    ;
    assert(g.q_wg_bytes == 8192 || g.q_wg_bytes == 16384);
    assert((g.q_bytes as int) == (if g.n_wgs == 1 {
        g.q_wg_bytes as int
    } else {
        2 * (g.q_wg_bytes as int)
    })) by (nonlinear_arith)
        requires
            g.q_bytes == g.n_wgs * g.q_wg_bytes,
            g.n_wgs == 1 || g.n_wgs == 2,
    ;
    match inst {
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } } => {
            let lv = lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], lhs_r);
            let rv = lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], reg);
            assert(0 <= lv - rv < 4294967296);
            lemma_small_mod((lv - rv) as nat, 4294967296nat);
            let post = lemma_exec_u32_alu(env, pre, t, dst_r, lv - rv);
            lemma_sym_upd_r(ctx, t, sf, pre, post, (dst_r, TcSymU32::QTile, lv - rv));
            post
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            let lv = lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], lhs_r);
            let prod = lv * (val as int);
            assert(0 <= prod < 4294967296) by (nonlinear_arith)
                requires
                    prod == lv * (val as int),
                    0 <= lv < ctx.q_blocks(),
                    val == g.br,
                    ctx.q_blocks() * (g.br as int) <= 4096,
            ;
            lemma_small_mod(prod as nat, 4294967296nat);
            let post = lemma_exec_u32_alu(env, pre, t, dst_r, prod);
            lemma_sym_upd_r(ctx, t, sf, pre, post, (dst_r, TcSymU32::QCtaRow0, prod));
            post
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            let lv = lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], lhs_r);
            let rv = match rhs_u32 {
                U32Operand::Imm { val } => val as int,
                U32Operand::Reg { reg } => lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], reg),
            };
            assert(0 <= lv + rv < 4294967296);
            lemma_small_mod((lv + rv) as nat, 4294967296nat);
            let post = lemma_exec_u32_alu(env, pre, t, dst_r, lv + rv);
            let v_sym = sf_next.r[dst_r.id as int];
            assert(eval_tc_u32(g, &ctx.l, ctx.place(), tc, v_sym) == Some(lv + rv));
            lemma_sym_upd_r(ctx, t, sf, pre, post, (dst_r, v_sym, lv + rv));
            post
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => {
            let av = lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], a_r);
            let cv = lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], c_r);
            let res = av * (val as int) + cv;
            assert(0 <= res < 4294967296);
            lemma_small_mod(res as nat, 4294967296nat);
            let post = lemma_exec_u32_alu(env, pre, t, dst_r, res);
            let v_sym = sf_next.r[dst_r.id as int];
            assert(eval_tc_u32(g, &ctx.l, ctx.place(), tc, v_sym) == Some(res));
            lemma_sym_upd_r(ctx, t, sf, pre, post, (dst_r, v_sym, res));
            post
        },
        KernelInst::SetpU32 { dst_p, lhs_r, .. } => {
            let _ = lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], lhs_r);
            assert(sf.p.len() == th.p.len()) by {
                reveal(tc_sym_agrees);
            }
            let post = lemma_exec_setp_u32(env, pre, t, dst_p, tc.coords.tid_x == 0);
            lemma_sym_upd_other(ctx, t, sf, sf_next, pre, post);
            post
        },
        _ => {
            assert(false);
            pre
        },
    }
}

proof fn lemma_sym_step_misc(
    ctx: TcCtaCtx,
    pre: CtaState,
    t: int,
    sf: TcSymView,
    sf_next: TcSymView,
) -> (post: CtaState)
    requires
        ctx.wf(),
        cta_state_shapes(pre, ctx.n_threads()),
        0 <= t < ctx.n_threads(),
        pre.threads[t].pc < ctx.lines().len(),
        ctx.lines()[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
        ),
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf,
            pre.threads[t],
            pre.ideal_regs[t],
        ),
        tc_sym_step_spec(ctx.geo(), sf, ctx.lines()[pre.threads[t].pc as int]->Inst_inst) == Some(
            sf_next,
        ),
        match ctx.lines()[pre.threads[t].pc as int]->Inst_inst {
            KernelInst::LoadParamTensorMap { .. }
            | KernelInst::ReadSpecial { .. }
            | KernelInst::MovU32 { .. }
            | KernelInst::SmemBase { .. }
            | KernelInst::CvtU64U32 { .. }
            | KernelInst::OrB64Imm { .. }
            | KernelInst::MovF32 { .. } => true,
            _ => false,
        },
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf_next,
            post.threads[t],
            post.ideal_regs[t],
        ),
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    let g = ctx.geo();
    let tc = ctx.members()[t];
    let th = pre.threads[t];
    let inst = ctx.lines()[th.pc as int]->Inst_inst;
    let env = tc_step_env(ctx);
    let wg_id = (tc.coords.tid_x as int) / 128;
    assert(wg_id == 0 || (g.n_wgs == 2 && wg_id == 1));
    assert(cta_q_tile(g, tc) == ctx.cta_q_tile() && cta_q_row0(g, tc) == ctx.q_cta_row0());
    assert(0 <= cta_q_row0(g, tc) < ctx.kv_limit() <= 4096);
    let rar = placement::general_binding(&ctx.l, ctx.place(), g.arena_region)->Some_0;
    assert(rar.base as int == ctx.arena_base());
    assert(wg_id * (g.q_wg_bytes as int) == (if wg_id == 0 {
        0
    } else {
        g.q_wg_bytes as int
    })) by (nonlinear_arith)
        requires
            wg_id == 0 || wg_id == 1,
    ;
    assert(g.q_wg_bytes == 8192 || g.q_wg_bytes == 16384);
    assert((g.q_bytes as int) == (if g.n_wgs == 1 {
        g.q_wg_bytes as int
    } else {
        2 * (g.q_wg_bytes as int)
    })) by (nonlinear_arith)
        requires
            g.q_bytes == g.n_wgs * g.q_wg_bytes,
            g.n_wgs == 1 || g.n_wgs == 2,
    ;
    assert(sf.r.len() == th.r.len() && sf.rd.len() == th.rd.len() && sf.f.len() == th.f.len()) by {
        reveal(tc_sym_agrees);
    }
    match inst {
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
            let v = tc.params_u64[param_id] as int;
            let post = lemma_exec_u64(env, pre, t, dst_rd, v);
            lemma_sym_upd_other(ctx, t, sf, sf_next, pre, post);
            post
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            let v = spec_read_special(tc.coords, reg);
            let post = lemma_exec_u32_src(env, pre, t, dst_r, v);
            let v_sym = sf_next.r[dst_r.id as int];
            lemma_sym_upd_r(ctx, t, sf, pre, post, (dst_r, v_sym, v));
            post
        },
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
            let post = lemma_exec_u32_src(env, pre, t, dst_r, val as int);
            lemma_sym_upd_r(ctx, t, sf, pre, post, (dst_r, TcSymU32::Const { val }, val as int));
            post
        },
        KernelInst::SmemBase { dst_r, region_id } => {
            let r = placement::general_binding(&ctx.l, ctx.place(), region_id)->Some_0;
            let post = lemma_exec_u32_src(env, pre, t, dst_r, r.base as int);
            lemma_sym_upd_r(
                ctx,
                t,
                sf,
                pre,
                post,
                (dst_r, TcSymU32::SmemOff { region: region_id, off: 0 }, r.base as int),
            );
            post
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            let v = lemma_sym_get_r(ctx, t, sf, th, pre.ideal_regs[t], src_r);
            let post = lemma_exec_u64(env, pre, t, dst_rd, v);
            lemma_sym_upd_other(ctx, t, sf, sf_next, pre, post);
            post
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => {
            assert(spec_current_rd(th, src_rd) == Ok(
                eval_tc_u64(g, &ctx.l, ctx.place(), tc, sf.rd[src_rd.id as int])->Some_0,
            )) by {
                reveal(tc_sym_agrees);
                let _ = sf.rd[src_rd.id as int];
            }
            let rar = placement::general_binding(&ctx.l, ctx.place(), g.arena_region)->Some_0;
            assert(rar.base as int == ctx.arena_base() && (rar.base as int) % 16 == 0);
            assert(wg_id * (g.q_wg_bytes as int) == (if wg_id == 0 {
                0
            } else {
                g.q_wg_bytes as int
            })) by (nonlinear_arith)
                requires
                    wg_id == 0 || wg_id == 1,
            ;
            assert(g.q_wg_bytes == 8192 || g.q_wg_bytes == 16384);
            assert((g.q_bytes as int) == (if g.n_wgs == 1 {
                g.q_wg_bytes as int
            } else {
                2 * (g.q_wg_bytes as int)
            })) by (nonlinear_arith)
                requires
                    g.q_bytes == g.n_wgs * g.q_wg_bytes,
                    g.n_wgs == 1 || g.n_wgs == 2,
            ;
            assert((g.q_wg_bytes as int) % 16 == 0);
            let addr = match sf.rd[src_rd.id as int] {
                TcSymU64::DescWideQWg { off } => (rar.base as int) + wg_id * (g.q_wg_bytes as int)
                    + (off as int),
                TcSymU64::DescWideArena { off } => (rar.base as int) + (off as int),
                _ => 0,
            };
            assert(0 <= addr < 4294967296 && addr % 16 == 0);
            lemma_div_denominator(addr, 16, 16384);
            lemma_fundamental_div_mod(addr, 262144);
            assert((addr / 16) % 16384 == (addr % 262144) / 16) by (nonlinear_arith)
                requires
                    addr >= 0,
                    addr % 16 == 0,
                    addr == 262144 * (addr / 262144) + (addr % 262144),
                    0 <= addr % 262144 < 262144,
            ;
            lemma_gmma_desc_or(addr, SwizzleKind::Xor128B);
            assert(crate::tiled::pipeline::sym_val::wgmma_desc_upper_imm(SwizzleKind::Xor128B)
                == WGMMA_XOR128B_UPPER) by (bit_vector);
            assert(crate::tiled::pipeline::sym_val::swizzle_period_bytes(SwizzleKind::Xor128B)
                == 128);
            let enc = encode_general_wgmma_desc(addr, 16, 1024, SwizzleKind::Xor128B);
            let post = lemma_exec_u64(env, pre, t, dst_rd, enc);
            lemma_sym_upd_other(ctx, t, sf, sf_next, pre, post);
            post
        },
        KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } } => {
            assert(Storage::F32.finite(bits as int)) by {
                reveal(vstd::arithmetic::power::pow);
                assert(Storage::F32.finite(0) && Storage::F32.finite(0xc180_0000)) by (compute);
            }
            let post = lemma_exec_mov_f32(env, pre, t, dst_f, bits as int);
            lemma_sym_upd_other(ctx, t, sf, sf_next, pre, post);
            post
        },
        _ => {
            assert(false);
            pre
        },
    }
}

/// Top-level single-step soundness for `tc_sym_step_spec`.
pub proof fn lemma_tc_sym_step_sound(
    ctx: TcCtaCtx,
    pre: CtaState,
    t: int,
    sf: TcSymView,
    sf_next: TcSymView,
) -> (post: CtaState)
    requires
        ctx.wf(),
        cta_state_shapes(pre, ctx.n_threads()),
        0 <= t < ctx.n_threads(),
        pre.threads[t].pc < ctx.lines().len(),
        ctx.lines()[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
        ),
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf,
            pre.threads[t],
            pre.ideal_regs[t],
        ),
        tc_sym_step_spec(ctx.geo(), sf, ctx.lines()[pre.threads[t].pc as int]->Inst_inst) == Some(
            sf_next,
        ),
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf_next,
            post.threads[t],
            post.ideal_regs[t],
        ),
{
    match ctx.lines()[pre.threads[t].pc as int]->Inst_inst {
        KernelInst::ShrU32 { .. } => lemma_sym_step_shr(ctx, pre, t, sf, sf_next),
        KernelInst::AndB32 { .. } => lemma_sym_step_and(ctx, pre, t, sf, sf_next),
        KernelInst::ShlB32 { .. } => lemma_sym_step_shl(ctx, pre, t, sf, sf_next),
        KernelInst::SubU32 { .. }
        | KernelInst::MulLoU32 { .. }
        | KernelInst::AddU32 { .. }
        | KernelInst::MadLoU32 { .. }
        | KernelInst::SetpU32 { .. } => lemma_sym_step_arith(ctx, pre, t, sf, sf_next),
        _ => lemma_sym_step_misc(ctx, pre, t, sf, sf_next),
    }
}

} // verus!
