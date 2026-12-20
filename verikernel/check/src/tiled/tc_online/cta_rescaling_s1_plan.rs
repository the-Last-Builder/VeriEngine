//! Stage-1 score scaling (`1/sqrt(D)`), causal masking (`-16.0`), and local
//! row-max reduction (`scale_pc .. max_shfl0_pc`) step preservation across
//! Hopper (`Wgmma`) and Blackwell (`MmaSync`).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_prologue_aux::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_regs::*;
use super::plan_extract::*;
use super::plan_loop_shared::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Injectivity of `(tc_o_row(t, si), tc_s_col(t, si))` across threads in a CTA.
pub proof fn lemma_s_coord_injective(ctx: TcCtaCtx, t1: int, i1: int, t2: int, i2: int)
    requires
        ctx.wf(),
        0 <= t1 < ctx.n_threads() && 0 <= t2 < ctx.n_threads(),
        0 <= i1 < ctx.geo().s_reg_count() as int && 0 <= i2 < ctx.geo().s_reg_count() as int,
        tc_o_row(ctx, t1, i1) == tc_o_row(ctx, t2, i2),
        tc_s_col(ctx, t1, i1) == tc_s_col(ctx, t2, i2),
    ensures
        t1 == t2 && i1 == i2,
{
    lemma_prologue_geo_facts(ctx);
    let l1 = t1 % 32;
    let l2 = t2 % 32;
    let w1 = (t1 % 128) / 32;
    let w2 = (t2 % 128) / 32;
    let g1 = t1 / 128;
    let g2 = t2 / 128;
    assert(t1 == 128 * g1 + 32 * w1 + l1 && t2 == 128 * g2 + 32 * w2 + l2);
    assert(g1 == g2 && w1 == w2 && l1 / 4 == l2 / 4 && ((i1 % 4) < 2) == ((i2 % 4) < 2));
    assert(l1 % 4 == l2 % 4 && i1 / 4 == i2 / 4 && i1 % 2 == i2 % 2);
}

/// Extract `[scale_pc .. max_shfl0_pc)` plan & register disjointness facts (single reveal).
#[verifier::rlimit(30)]
pub proof fn lemma_rescaling_s1_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let geo = ctx.geo();
            let regs = &ctx.plan.regs;
            let pcs = ctx.plan.pcs;
            let lp = &ctx.plan.lp;
            let lmax_pc = if geo.backend == TcBackend::Wgmma {
                pcs.scale_pc as int + 131
            } else {
                pcs.scale_pc as int + 63
            };
            &&& spec_labels_unique(ctx.lines())
            &&& lp.lsc@.len() == 16 && lp.s_regs@.len() == geo.s_reg_count()
            &&& tc_local_max_valid(ctx.lines(), lp.s_regs@, lp.f_sc, lmax_pc)
            &&& pcs.max_shfl0_pc as int == lmax_pc + (geo.s_reg_count() as int)
            &&& (geo.backend == TcBackend::Wgmma ==> {
                &&& lp.is_diag_p is Some && (lp.is_diag_p->Some_0.id as int)
                    < ctx.p.reg_p_count as int
                &&& lp.is_diag_p->Some_0.id != regs.is_leader.id && lp.is_diag_p->Some_0.id
                    != lp.loop_p.id
                &&& (forall|i: int|
                    #![trigger ctx.lines()[pcs.scale_pc as int + i]]
                    0 <= i < 32 ==> ctx.lines()[pcs.scale_pc as int + i] == (FlatPtxLine::Inst {
                        inst: KernelInst::MulRnF32 {
                            dst_f: lp.s_regs@[i],
                            lhs_f: lp.s_regs@[i],
                            rhs_f32: tc_inv_sqrt_op(geo.feat_dim),
                        },
                    }))
                &&& ctx.lines()[pcs.scale_pc as int + 32] == (FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p: lp.is_diag_p->Some_0,
                        op: CmpOp::Ge,
                        lhs_r: regs.kv_j,
                        rhs_u32: U32Operand::Reg { reg: regs.q_wg_row0 },
                    },
                })
                &&& wgmma_mask_block_valid(
                    ctx.lines(),
                    regs,
                    lp,
                    pcs.scale_pc as int + 33,
                    pcs.scale_pc as int + 130,
                    TC_NEG_16,
                )
            })
            &&& (geo.backend == TcBackend::MmaSync ==> {
                &&& regs.row1_glob is Some
                &&& ctx.lines()[pcs.scale_pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: lp.lsc@[0],
                        lhs_r: regs.kv_j,
                        rhs_u32: U32Operand::Reg { reg: regs.pair },
                    },
                })
                &&& (forall|i: int|
                    #![trigger mma_mask1_off(i)]
                    0 <= i < 16 ==> {
                        let p = pcs.scale_pc as int + 1 + mma_mask1_off(i);
                        let c_off: u32 = (8 * (i / 4) + (i % 2)) as u32;
                        let j_r = if c_off == 0 {
                            lp.lsc@[0]
                        } else {
                            lp.lsc@[1]
                        };
                        let sp_pc = if c_off == 0 {
                            p + 1
                        } else {
                            p + 2
                        };
                        let row_r = if (i % 4) < 2 {
                            regs.row0_glob
                        } else {
                            regs.row1_glob->Some_0
                        };
                        let sr = lp.s_regs@[i];
                        &&& ctx.lines()[p] == (FlatPtxLine::Inst {
                            inst: KernelInst::MulRnF32 {
                                dst_f: sr,
                                lhs_f: sr,
                                rhs_f32: tc_inv_sqrt_op(geo.feat_dim),
                            },
                        })
                        &&& (c_off > 0 ==> ctx.lines()[p + 1] == (FlatPtxLine::Inst {
                            inst: KernelInst::AddU32 {
                                dst_r: lp.lsc@[1],
                                lhs_r: lp.lsc@[0],
                                rhs_u32: U32Operand::Imm { val: c_off },
                            },
                        }))
                        &&& ctx.lines()[sp_pc] == (FlatPtxLine::Inst {
                            inst: KernelInst::SetpU32 {
                                dst_p: lp.loop_p,
                                op: CmpOp::Gt,
                                lhs_r: j_r,
                                rhs_u32: U32Operand::Reg { reg: row_r },
                            },
                        })
                        &&& ctx.lines()[sp_pc + 1] == (FlatPtxLine::Inst {
                            inst: KernelInst::SelpF32 {
                                dst_f: sr,
                                a_f32: F32Operand::Bits { bits: TC_NEG_16 },
                                b_f: sr,
                                pred: lp.loop_p,
                            },
                        })
                    })
            })
            &&& (lp.loop_p.id as int) < ctx.p.reg_p_count as int && lp.loop_p.id
                != regs.is_leader.id
            &&& (forall|k: int|
                #![trigger lp.lsc@[k]]
                0 <= k < 3 ==> {
                    let r = lp.lsc@[k];
                    &&& (r.id as int) < ctx.p.reg_r_count as int && !persist_r_ids(regs).contains(
                        r.id,
                    )
                    &&& !loop_state_r_ids(regs).contains(r.id)
                    &&& r.id != lp.lsc@[14].id && r.id != lp.lsc@[15].id
                })
            &&& lp.lsc@[0].id != lp.lsc@[1].id && lp.lsc@[0].id != lp.lsc@[2].id && lp.lsc@[1].id
                != lp.lsc@[2].id
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_rescaling_plan(ctx);
    lemma_rescaling_registers(ctx);
    assert(tc_plan_valid(&ctx.s, &ctx.p, &ctx.l, ctx.lines(), &ctx.plan, &ctx.pm)
        && spec_labels_unique(ctx.lines())) by {
        reveal(TcCtaCtx::wf);
    }
    reveal(tc_plan_valid);
    reveal(tc_regs_disjoint);
    if ctx.geo().backend == TcBackend::Wgmma {
        reveal(tc_wgmma_loop_valid);
    } else {
        reveal(tc_mma_loop_valid);
    }
}

} // verus!
