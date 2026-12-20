//! Hopper register bounds and disjointness.
use super::cta_ctx::*;
use super::cta_wgmma_geo::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::plan_extract::*;
use super::plan_prologue::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_lower_body_regs_ok(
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
                lemma_lower_body_regs_ok(rest, start + need, p, hw);
            },
            KernelStmt::If { then_body, else_body, .. } => {
                let t_need = spec_label_need(then_body@);
                if else_body@.len() == 0 {
                    lemma_lower_body_regs_ok(then_body@, start + 1, p, hw);
                    lemma_lower_body_regs_ok(rest, start + 1 + t_need, p, hw);
                } else {
                    let e_need = spec_label_need(else_body@);
                    lemma_lower_body_regs_ok(then_body@, start + 2, p, hw);
                    lemma_lower_body_regs_ok(else_body@, start + 2 + t_need, p, hw);
                    lemma_lower_body_regs_ok(rest, start + 2 + t_need + e_need, p, hw);
                }
            },
            KernelStmt::WhileLtU32 { body: loop_body, .. } => {
                let b_need = spec_label_need(loop_body@);
                lemma_lower_body_regs_ok(loop_body@, start + 2, p, hw);
                lemma_lower_body_regs_ok(rest, start + 2 + b_need, p, hw);
            },
        }
    }
}

proof fn lemma_hopper_s1_rd_lines(lines: Seq<FlatPtxLine>, geo: TcGeo, plan: &TcOnlinePlan)
    requires
        geo.backend == TcBackend::Wgmma && (geo.d_halves == 1 || geo.d_halves == 2),
        tc_wgmma_loop_valid(lines, geo, &plan.regs, &plan.pcs, &plan.lp),
    ensures
        plan.lp.lsc@.len() == 16 && plan.lp.s_regs@.len() == 32,
        plan.regs.dq0 is Some && plan.regs.dvt0 is Some,
        plan.lp.dk0 is Some && plan.lp.da_s is Some && plan.lp.db_s is Some,
        geo.d_halves == 2 ==> plan.regs.dq1 is Some && plan.lp.dk1 is Some,
        plan.regs.gwarp is Some && plan.regs.dst_row_lane is Some && plan.regs.dst_col_lane is Some,
        ({
            let s1 = plan.pcs.stage1_pc as int;
            let pf = wgmma_s1_fence_pc(geo, s1);
            &&& 0 <= s1 + 2 < lines.len() && 0 <= pf + 3 < lines.len()
            &&& lines[s1 + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::CvtU64U32 { dst_rd: plan.lp.dk0->Some_0, src_r: plan.lp.lsc@[3] },
            })
            &&& lines[pf + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU64Imm {
                    dst_rd: plan.lp.da_s->Some_0,
                    lhs_rd: plan.regs.dq0->Some_0,
                    imm64: 2,
                },
            })
            &&& lines[pf + 3] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU64Imm {
                    dst_rd: plan.lp.db_s->Some_0,
                    lhs_rd: plan.lp.dk0->Some_0,
                    imm64: 2,
                },
            })
            &&& (geo.d_halves == 2 ==> 0 <= s1 + 7 < lines.len() && lines[s1 + 7] == (
            FlatPtxLine::Inst {
                inst: KernelInst::CvtU64U32 { dst_rd: plan.lp.dk1->Some_0, src_r: plan.lp.lsc@[4] },
            }))
        }),
{
    reveal(tc_wgmma_loop_valid);
    touch(lines[wgmma_s1_fence_pc(geo, plan.pcs.stage1_pc as int) + 2 + 3 * (1 - 1)]);
}

/// Unpack `tc_regs_disjoint` and Hopper `Reg64`/`Reg32`/`RegF32` bounds without revealing `tc_plan_valid`.
pub proof fn lemma_hopper_regs_disjoint(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        tc_regs_disjoint(&ctx.p, &ctx.plan.geo, &ctx.plan.regs, &ctx.plan.lp, &ctx.plan.epi),
        ctx.plan.lp.lsc@.len() == 16 && ctx.plan.lp.s_regs@.len() == 32,
        ctx.plan.regs.o_regs@.len() == ctx.geo().o_reg_count(),
        ctx.plan.regs.dq0 is Some && ctx.plan.regs.dvt0 is Some,
        ctx.plan.lp.dk0 is Some && ctx.plan.lp.da_s is Some && ctx.plan.lp.db_s is Some,
        ctx.plan.lp.dk0->Some_0.id < ctx.p.reg_rd_count,
        ctx.plan.lp.da_s->Some_0.id < ctx.p.reg_rd_count,
        ctx.plan.lp.db_s->Some_0.id < ctx.p.reg_rd_count,
        ctx.geo().d_halves == 2 ==> ctx.plan.regs.dq1 is Some && ctx.plan.lp.dk1 is Some
            && ctx.plan.lp.dk1->Some_0.id < ctx.p.reg_rd_count,
        ctx.plan.regs.warp is Some && ctx.plan.regs.gwarp is Some,
        ctx.plan.regs.dst_row_lane is Some && ctx.plan.regs.dst_col_lane is Some,
        forall|i: int| 0 <= i < 16 ==> (#[trigger] ctx.plan.lp.lsc@[i]).id < ctx.p.reg_r_count,
        forall|i: int, j: int|
            0 <= i < j < 16 ==> (#[trigger] ctx.plan.lp.lsc@[i]).id != (
            #[trigger] ctx.plan.lp.lsc@[j]).id,
        forall|i: int| 0 <= i < 32 ==> (#[trigger] ctx.plan.lp.s_regs@[i]).id < ctx.p.reg_f_count,
        forall|i: int, j: int|
            0 <= i < j < 32 ==> (#[trigger] ctx.plan.lp.s_regs@[i]).id != (
            #[trigger] ctx.plan.lp.s_regs@[j]).id,
        forall|i: int|
            0 <= i < ctx.plan.regs.o_regs@.len() ==> (#[trigger] ctx.plan.regs.o_regs@[i]).id
                < ctx.p.reg_f_count,
        forall|i: int, j: int|
            0 <= i < j < ctx.plan.regs.o_regs@.len() ==> (#[trigger] ctx.plan.regs.o_regs@[i]).id
                != (#[trigger] ctx.plan.regs.o_regs@[j]).id,
{
    lemma_hopper_pcs_order(ctx);
    assert(tc_wgmma_loop_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.lp)
        && tc_prologue_valid(&ctx.p, ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.pm)
        && tc_regs_disjoint(&ctx.p, &ctx.plan.geo, &ctx.plan.regs, &ctx.plan.lp, &ctx.plan.epi)
        && spec_body_regs_and_arch_ok(ctx.p.body@, &ctx.p, spec_hw_profile(ctx.l.target_arch))) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
    }
    lemma_hopper_s1_rd_lines(ctx.lines(), ctx.geo(), &ctx.plan);
    let hw = spec_hw_profile(ctx.l.target_arch);
    lemma_lower_body_regs_ok(ctx.p.body@, 1nat, &ctx.p, hw);
    let lb = spec_lower_body(ctx.p.body@, 1nat);
    let s1 = ctx.plan.pcs.stage1_pc as int;
    let pf = wgmma_s1_fence_pc(ctx.geo(), s1);
    assert(ctx.lines() == lb.push(FlatPtxLine::Ret));
    assert(lb[s1 + 2] == ctx.lines()[s1 + 2] && lb[pf + 2] == ctx.lines()[pf + 2] && lb[pf + 3]
        == ctx.lines()[pf + 3]);
    if ctx.geo().d_halves == 2 {
        assert(lb[s1 + 7] == ctx.lines()[s1 + 7]);
    }
    assert(ctx.plan.regs.warp is Some) by {
        reveal(tc_prologue_valid);
        reveal(tc_loop_entry_regs_ok);
    }
    reveal(tc_regs_disjoint);
}

} // verus!
