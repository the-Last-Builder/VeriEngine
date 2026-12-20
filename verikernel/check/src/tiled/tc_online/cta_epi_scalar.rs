//! Reciprocal and multiply steps for the normalized output registers.
use super::cta_ctx::*;
use super::cta_epi_inv::*;
use super::cta_epi_math::*;
use super::cta_epi_plan::*;
use super::cta_exec_ctrl::*;
use super::cta_exec_f32::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_sym_aux::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_scalar_result(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
) -> bool {
    let a = pre.threads[t];
    let b = post.threads[t];
    &&& tc_step_env(ctx).step_single(pre, post, t)
    &&& (forall|p: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p, t) ==> p == post)
    &&& cta_nonbranch_frame(pre, post, t)
    &&& b.pc == a.pc + 1 && b.mem == a.mem && b.r == a.r && b.rd == a.rd && b.p == a.p
    &&& tc_epi_norm_ok(ctx, post, g2, t)
    &&& g2 == (TcCtaGhost { th: g2.th, ..g })
    &&& g2.th.len() == g.th.len()
    &&& g2.th[t] == (TcThreadGhost { o_norm_f32: g2.th[t].o_norm_f32, ..g.th[t] })
    &&& g2.th[t].o_norm_f32.len() == g.th[t].o_norm_f32.len()
    &&& forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> #[trigger] g2.th[u] == g.th[u]
}

pub proof fn lemma_epi_recip(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        tc_epi_norm_ok(ctx, pre, g, t),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
        ),
        ctx.plan.pcs.epi_rcp_pc + 1 <= pre.threads[t].pc <= ctx.plan.pcs.epi_rcp_pc + 2,
    ensures
        epi_scalar_result(ctx, pre, res.0, g, res.1, t),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(cvt_rn_bf16_f32);
    hide(rcp_approx_ftz_f32);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(hw_packed::castable);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_norm_plan(ctx);
    reveal(tc_inv_shapes);
    let geo = ctx.geo();
    let regs = ctx.plan.regs;
    let epi = ctx.plan.epi;
    let pc = pre.threads[t].pc as int;
    let rcp = ctx.plan.pcs.epi_rcp_pc as int;
    let env = tc_step_env(ctx);
    let oi0: int = if pc == rcp + 1 {
        0
    } else {
        2
    };
    let dst = if pc == rcp + 1 {
        epi.inv0_r
    } else {
        epi.inv1_r
    };
    let row = tc_o_row(ctx, t, oi0);
    let col = tc_o_col(ctx, t, oi0);
    let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
    let acc = g.th[t].o_acc[oi0];
    assert(epi_norm_cell(ctx, pre, g, t, oi0));
    lemma_epi_numerics(ctx, pre, g, t, oi0);
    let w0 = choose|r: int| rcp_approx_ftz_f32(ctx.l.target_arch, acc.mass_word).allows(r);
    let fold = rv.samples().fold(0, acc.k_done, acc.m_ideal);
    let (post, out) = lemma_exec_f32_unary(env, pre, t, dst, w0, Cut::point(1real).div(fold.mass));
    assert(rcp_approx_ftz_f32(ctx.l.target_arch, acc.mass_word).allows(out));
    assert forall|i: int| 0 <= i < geo.o_reg_count() implies #[trigger] epi_norm_cell(
        ctx,
        post,
        g,
        t,
        i,
    ) by {
        assert(epi_norm_cell(ctx, pre, g, t, i));
        assert(regs.o_regs@[i].id != dst.id);
        if (i % 4 < 2) == (oi0 == 0) {
            let ai = g.th[t].o_acc[i];
            let ri = tc_o_row(ctx, t, i);
            let vi = ctx.row_vecs(ri, tc_o_col(ctx, t, i), g.row_scores[ri - ctx.q_cta_row0()]);
            assert(ai.mass_word == acc.mass_word);
            assert(vi.samples().fold(0, ai.k_done, ai.m_ideal).mass == fold.mass);
        }
    }
    (post, g)
}

pub proof fn lemma_epi_mul(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        tc_epi_norm_ok(ctx, pre, g, t),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
        ),
        ctx.plan.pcs.epi_rcp_pc + 3 <= pre.threads[t].pc < ctx.plan.pcs.epi_bar0_pc as nat,
    ensures
        epi_scalar_result(ctx, pre, res.0, g, res.1, t),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(cvt_rn_bf16_f32);
    hide(rcp_approx_ftz_f32);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(hw_packed::castable);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_norm_plan(ctx);
    reveal(tc_inv_shapes);
    let geo = ctx.geo();
    let regs = ctx.plan.regs;
    let epi = ctx.plan.epi;
    let pc = pre.threads[t].pc as int;
    let rcp = ctx.plan.pcs.epi_rcp_pc as int;
    let env = tc_step_env(ctx);
    let oi = pc - (rcp + 3);
    let row = tc_o_row(ctx, t, oi);
    let col = tc_o_col(ctx, t, oi);
    let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
    let acc = g.th[t].o_acc[oi];
    let inv_r = if (oi % 4) < 2 {
        epi.inv0_r
    } else {
        epi.inv1_r
    };
    let r_word = spec_current_f(pre.threads[t], inv_r)->Ok_0;
    assert(epi_norm_cell(ctx, pre, g, t, oi));
    assert(ctx.lines()[rcp + 3 + oi] is Inst);
    lemma_epi_numerics(ctx, pre, g, t, oi);
    let w0 = choose|q: int| mul_rn_f32(ctx.l.target_arch, acc.num_word, r_word).allows(q);
    let fold = rv.samples().fold(0, acc.k_done, acc.m_ideal);
    let (post, q) = lemma_exec_f32_bin(
        env,
        pre,
        t,
        regs.o_regs@[oi],
        w0,
        fold.numerator.mul(Cut::point(1real).div(fold.mass)),
    );
    assert(mul_rn_f32(ctx.l.target_arch, acc.num_word, r_word).allows(q));
    let g2 = TcCtaGhost {
        th: g.th.update(
            t,
            TcThreadGhost { o_norm_f32: g.th[t].o_norm_f32.update(oi, q), ..g.th[t] },
        ),
        ..g
    };
    assert(g2.th[t].o_norm_f32[oi] == q);
    assert(epi_norm_cell(ctx, post, g2, t, oi));
    assert forall|i: int| 0 <= i < geo.o_reg_count() implies #[trigger] epi_norm_cell(
        ctx,
        post,
        g2,
        t,
        i,
    ) by {
        assert(epi_norm_cell(ctx, pre, g, t, i));
        if i != oi {
            assert(regs.o_regs@[i].id != regs.o_regs@[oi].id);
            assert(g2.th[t].o_norm_f32[i] == g.th[t].o_norm_f32[i]);
        }
    }
    (post, g2)
}

} // verus!
