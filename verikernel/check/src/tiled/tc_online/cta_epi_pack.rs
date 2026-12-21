//! Pack pairs of normalized values with their ideal register values.
use super::cta_ctx::*;
use super::cta_epi_frame::*;
use super::cta_epi_inv::*;
use super::cta_epi_math::*;
use super::cta_epi_plan::*;
use super::cta_epi_st_plan::*;
use super::cta_exec_ctrl::*;
use super::cta_exec_f32::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_th::*;
use super::cta_sym_aux::*;
use super::plan_epi::*;
use super::plan_pat::*;
use crate::model_proofs::hardware_packed as hw_pk_proofs;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::*;
use vstd::prelude::*;

verus! {

proof fn lemma_epi_unpack(arch: TargetArch, hi: int, lo: int, out: int)
    requires
        cvt_rn_bf16x2_f32(arch, hi, lo).allows(out),
    ensures
        0 <= out < 4294967296,
        cvt_rn_bf16_f32(arch, hi).allows(out / 65536),
        cvt_rn_bf16_f32(arch, lo).allows(out % 65536),
{
    hide(cvt_rn_bf16_f32);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    hw_pk_proofs::lemma_packed_halves(arch, hi, lo, out);
}

pub open spec fn epi_st_result(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
) -> bool {
    &&& tc_step_env(ctx).step_single(pre, post, t)
    &&& (forall|p: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p, t) ==> p == post)
    &&& cta_nonbranch_frame(pre, post, t)
    &&& post.threads[t].pc == pre.threads[t].pc + 1 && post.threads[t].mem == pre.threads[t].mem
    &&& epi_regs(ctx, pre, post, t)
    &&& tc_epi_st_ok(ctx, post, g2, t)
    &&& g2 == (TcCtaGhost { th: g2.th, ..g }) && g2.th.len() == g.th.len()
    &&& g2.th[t] == (TcThreadGhost { o_out_bf16: g2.th[t].o_out_bf16, ..g.th[t] })
    &&& g2.th[t].o_out_bf16.len() == g.th[t].o_out_bf16.len()
    &&& forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> #[trigger] g2.th[u] == g.th[u]
}

pub proof fn lemma_epi_pack_next(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res: (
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
        0 <= epi_st_sub(ctx, pre.threads[t].pc) < 4,
    ensures
        epi_st_result(ctx, pre, res.0, g, res.1, t),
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
    lemma_epi_members(ctx);
    let pc = pre.threads[t].pc;
    lemma_epi_st_decode(ctx, pc);
    let env = tc_step_env(ctx);
    let regs = ctx.plan.regs;
    let epi = ctx.plan.epi;
    let ord = epi_st_ord(ctx, pc);
    let sub = epi_st_sub(ctx, pc);
    let bi = ord * 8;

    reveal(tc_inv_shapes);
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_epi_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
    }
    assert(tc_epi_st_ok(ctx, pre, g, t)) by {
        reveal(tc_epi_local_inv);
    }
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, t, ctx.lines()[pc as int]->Inst_inst));
    assert(epi_st_ord(ctx, pc + 1) == ord && epi_st_sub(ctx, pc + 1) == sub + 1);
    let oi = bi + 2 * sub;
    let lo = g.th[t].o_norm_f32[oi];
    let hi = g.th[t].o_norm_f32[oi + 1];
    let arch = ctx.l.target_arch;
    assert(0 <= oi && oi + 1 < ctx.geo().o_reg_count());
    assert(ctx.members()[t].target_arch == arch);
    assert(spec_current_f(pre.threads[t], regs.o_regs@[oi]) == Ok(lo));
    assert(spec_current_f(pre.threads[t], regs.o_regs@[oi + 1]) == Ok(hi));
    let w0 = hw_pk_proofs::lemma_packed_exists(arch, hi, lo);
    let (post, out) = lemma_exec_cvt_bf16x2(env, pre, t, epi.v_regs[sub], w0);
    lemma_epi_unpack(arch, hi, lo, out);
    let v = g.th[t].o_out_bf16.update(oi, (out % 65536) as u16).update(
        oi + 1,
        (out / 65536) as u16,
    );
    assert(tc_o_row(ctx, t, oi) == tc_o_row(ctx, t, oi + 1));
    let g2 = TcCtaGhost { th: g.th.update(t, TcThreadGhost { o_out_bf16: v, ..g.th[t] }), ..g };
    assert(v[oi] == (out % 65536) as u16 && v[oi + 1] == (out / 65536) as u16);
    assert(out == v[oi] as int + 65536 * (v[oi + 1] as int));
    assert(epi_pack(ctx, post, g2, t, ord, sub));
    assert forall|i: int| 0 <= i < sub implies #[trigger] epi_pack(ctx, post, g2, t, ord, i) by {
        assert(epi_pack(ctx, pre, g, t, ord, i));
        assert(epi.v_regs[i].id != epi.v_regs[sub].id);
        assert(v[bi + 2 * i] == g.th[t].o_out_bf16[bi + 2 * i] && v[bi + 2 * i + 1]
            == g.th[t].o_out_bf16[bi + 2 * i + 1]);
    }
    assert(tc_epi_st_ok(ctx, post, g2, t));
    (post, g2)
}

} // verus!
