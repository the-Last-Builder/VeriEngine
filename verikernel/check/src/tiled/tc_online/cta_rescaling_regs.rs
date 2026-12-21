//! Register bounds for both causal predicates and the persistent F32 registers.
use super::cta_ctx::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_plan::*;
use super::plan_extract::*;
use super::plan_loop_shared::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_rescaling_lower_regs(
    body: Seq<KernelStmt>,
    start: nat,
    p: &KernelProgram,
    hw: HwNumericProfile,
)
    requires
        spec_body_regs_and_arch_ok(body, p, hw),
    ensures
        forall|i: int|
            0 <= i < spec_lower_body(body, start).len() ==> match #[trigger] spec_lower_body(
                body,
                start,
            )[i] {
                FlatPtxLine::Inst { inst } => spec_inst_regs_and_arch_ok(inst, p, hw),
                _ => true,
            },
    decreases body,
{
    if body.len() > 0 {
        let rest = body.skip(1);
        match body[0] {
            KernelStmt::Inst { inst, .. } => {
                let need = match inst {
                    KernelInst::MbarrierWaitParity { .. } => 1nat,
                    _ => 0nat,
                };
                lemma_rescaling_lower_regs(rest, start + need, p, hw);
            },
            KernelStmt::If { then_body, else_body, .. } => {
                let t_need = spec_label_need(then_body@);
                if else_body@.len() == 0 {
                    lemma_rescaling_lower_regs(then_body@, start + 1, p, hw);
                    lemma_rescaling_lower_regs(rest, start + 1 + t_need, p, hw);
                } else {
                    let e_need = spec_label_need(else_body@);
                    lemma_rescaling_lower_regs(then_body@, start + 2, p, hw);
                    lemma_rescaling_lower_regs(else_body@, start + 2 + t_need, p, hw);
                    lemma_rescaling_lower_regs(rest, start + 2 + t_need + e_need, p, hw);
                }
            },
            KernelStmt::WhileLtU32 { body: loop_body, .. } => {
                let b_need = spec_label_need(loop_body@);
                lemma_rescaling_lower_regs(loop_body@, start + 2, p, hw);
                lemma_rescaling_lower_regs(rest, start + 2 + b_need, p, hw);
            },
        }
    }
}

proof fn lemma_inst_regs(ctx: TcCtaCtx, pc: int)
    requires
        ctx.wf(),
        0 <= pc < ctx.lines().len(),
        ctx.lines()[pc] is Inst,
    ensures
        spec_inst_regs_and_arch_ok(
            ctx.lines()[pc]->Inst_inst,
            &ctx.p,
            spec_hw_profile(ctx.l.target_arch),
        ),
{
    reveal(TcCtaCtx::wf);
    let hw = spec_hw_profile(ctx.l.target_arch);
    lemma_rescaling_lower_regs(ctx.p.body@, 1, &ctx.p, hw);
    let lines = spec_lower_body(ctx.p.body@, 1);
    assert(lines[pc] == ctx.lines()[pc]);
}

pub proof fn lemma_rescaling_registers(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let regs = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            &&& lp.loop_p.id < ctx.p.reg_p_count
            &&& (ctx.geo().backend == TcBackend::Wgmma ==> lp.is_diag_p is Some
                && lp.is_diag_p->Some_0.id < ctx.p.reg_p_count)
            &&& regs.m0.id < ctx.p.reg_f_count && regs.m1.id < ctx.p.reg_f_count
            &&& regs.l0.id < ctx.p.reg_f_count && regs.l1.id < ctx.p.reg_f_count
        }),
{
    lemma_rescaling_plan(ctx);
    let pcs = ctx.plan.pcs;
    let rp = pcs.rescale_pc as int;
    let body = pcs.loop_body_pc as int;
    let sc = pcs.scale_pc as int;
    assert(tc_loop_prefetch_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.lp, body)
        && tc_max_and_rescale_valid(
        ctx.lines(),
        &ctx.plan.regs,
        &ctx.plan.lp,
        pcs.max_shfl0_pc as int,
        pcs.max_shfl1_pc as int,
        rp,
    ) && (ctx.geo().backend == TcBackend::Wgmma ==> ctx.lines()[sc + 32] is Inst && ctx.lines()[sc
        + 32]->Inst_inst is SetpU32 && ctx.lines()[sc + 32]->Inst_inst->SetpU32_dst_p
        == ctx.plan.lp.is_diag_p->Some_0)) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        if ctx.geo().backend == TcBackend::Wgmma {
            reveal(tc_wgmma_loop_valid);
        } else {
            reveal(tc_mma_loop_valid);
        }
    }
    lemma_inst_regs(ctx, body);
    lemma_inst_regs(ctx, rp + 8);
    lemma_inst_regs(ctx, rp + 9);
    lemma_inst_regs(ctx, rp + 10);
    lemma_inst_regs(ctx, rp + 11);
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_inst_regs(ctx, sc + 32);
    }
}

pub proof fn lemma_rescaling_member(ctx: TcCtaCtx, t: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
    ensures
        ctx.members()[t].target_arch == ctx.l.target_arch,
{
    lemma_prologue_geo_facts(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    let g = ctx.geo();
    assert(ctx.l.block[0] == g.num_threads && ctx.l.block[1] == 1 && ctx.l.block[2] == 1);
    assert(((g.num_threads as nat) * 1nat) * 1nat == g.num_threads as nat) by (nonlinear_arith);
    assert(block_threads(&ctx.l) == ctx.n_threads());
    assert(grid_threads(&ctx.l, &ctx.inp) == grid_ctas(&ctx.l, &ctx.inp) * ctx.n_threads());
    let b = ctx.n_threads() as int;
    assert(0 <= ctx.c * b && ctx.c * b + b <= grid_threads(&ctx.l, &ctx.inp) as int)
        by (nonlinear_arith)
        requires
            0 <= ctx.c < grid_ctas(&ctx.l, &ctx.inp) as int,
            b == ctx.n_threads() as int,
            b >= 128,
            grid_threads(&ctx.l, &ctx.inp) == grid_ctas(&ctx.l, &ctx.inp) * ctx.n_threads(),
    ;

    let start = ctx.c * b;
    assert(0 <= start && start + b <= ctx.grid_ctxs().len());
    assert(ctx.members()[t] == ctx.grid_ctxs()[start + t]);
    assert(ctx.grid_ctxs()[start + t] == grid_context(
        &ctx.l,
        &ctx.inp,
        ctx.base,
        (start + t) as nat,
        ctx.choices,
    ));
}

} // verus!
