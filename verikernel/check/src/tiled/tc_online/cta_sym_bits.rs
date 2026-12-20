//! Symbolic step soundness for shifts, masks, and descriptor encoding.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_sym_aux::*;
use super::plan_pat::*;
use super::plan_sym::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_sym_step_shr(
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

pub(super) proof fn lemma_sym_step_and(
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

pub(super) proof fn lemma_sym_step_shl(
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

/// The low descriptor field stores the aligned address in units of 16 bytes.
proof fn lemma_desc_or(addr: int)
    requires
        0 <= addr < 4294967296,
        addr % 16 == 0,
    ensures
        spec_or_low((addr / 16) % 16384, WGMMA_XOR128B_UPPER as int, 64)
            == encode_general_wgmma_desc(addr, 16, 1024, SwizzleKind::Xor128B),
        0 <= encode_general_wgmma_desc(addr, 16, 1024, SwizzleKind::Xor128B) <= u64::MAX as int,
{
    hide(spec_or_low);
    lemma_mod_breakdown(addr, 16, 16384);
    assert((addr / 16) % 16384 == (addr % 262144) / 16);
    lemma_gmma_desc_or(addr, SwizzleKind::Xor128B);
    assert(crate::tiled::pipeline::sym_val::wgmma_desc_upper_imm(SwizzleKind::Xor128B)
        == WGMMA_XOR128B_UPPER) by (bit_vector);
    assert(crate::tiled::pipeline::sym_val::swizzle_period_bytes(SwizzleKind::Xor128B) == 128);
}

pub(super) proof fn lemma_sym_step_or(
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
        ctx.lines()[pre.threads[t].pc as int]->Inst_inst is OrB64Imm,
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
    hide(spec_or_low);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    let g = ctx.geo();
    let tc = ctx.members()[t];
    let th = pre.threads[t];
    let inst = ctx.lines()[th.pc as int]->Inst_inst;
    let env = tc_step_env(ctx);
    let wg_id = (tc.coords.tid_x as int) / 128;
    assert(wg_id == 0 || (g.n_wgs == 2 && wg_id == 1));
    match inst {
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => {
            let lo = lemma_sym_get_rd(ctx, t, sf, th, pre.ideal_regs[t], src_rd);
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
            let (addr, desc) = match sf.rd[src_rd.id as int] {
                TcSymU64::DescWideQWg { off } => (
                    (rar.base as int) + wg_id * (g.q_wg_bytes as int) + (off as int),
                    TcSymU64::WgmmaDescQWg { off },
                ),
                TcSymU64::DescWideArena { off } => (
                    (rar.base as int) + (off as int),
                    TcSymU64::WgmmaDescArena { off },
                ),
                _ => (0, TcSymU64::Unknown),
            };
            assert(0 <= addr < 4294967296 && addr % 16 == 0);
            assert(lo == (addr / 16) % 16384);
            assert(sf_next == TcSymView { rd: sf.rd.update(dst_rd.id as int, desc), ..sf });
            lemma_desc_or(addr);
            let enc = encode_general_wgmma_desc(addr, 16, 1024, SwizzleKind::Xor128B);
            assert(spec_eval_or_b64_imm(th, src_rd, imm64) == Ok(enc));
            assert(eval_tc_u64(g, &ctx.l, ctx.place(), tc, desc) == Some(enc));
            let post = lemma_exec_u64(env, pre, t, dst_rd, enc);
            lemma_sym_upd_other(ctx, t, sf, sf_next, pre, post);
            post
        },
        _ => {
            assert(false);
            pre
        },
    }
}

} // verus!
