//! Stage-2 `ex2` weights, causal zeroing, local+warp mass sum reduction,
//! `l0/l1` update, `TcBf16TileStep` construction, and `CvtRnBf16x2F32`
//! packing (`ex2_pc .. stage2_pc`) across Hopper and Blackwell.
use super::cta_ctx::*;
use super::cta_prologue_aux::*;
use super::cta_rescaling_plan::*;
use super::plan_extract::*;
use super::plan_loop_shared::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use crate::model_proofs::hardware_packed as hw_pk_proofs;
use crate::model_proofs::hardware_rounding::binary as hw_bin;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

/// Uniqueness of IEEE round-to-nearest-even `cvt_rn_bf16_f32`: at most one code is allowed.
pub proof fn lemma_cvt_bf16_unique(arch: TargetArch, a: int, b1: int, b2: int)
    requires
        cvt_rn_bf16_f32(arch, a).allows(b1),
        cvt_rn_bf16_f32(arch, a).allows(b2),
    ensures
        b1 == b2,
{
    let t = Storage::Bf16;
    let x = binary_value(Storage::F32, a);
    let neg = a >= Storage::F32.sign_bit();
    lemma_binary_value(Storage::F32, a);
    hw_pk_proofs::layout(b1);
    hw_pk_proofs::layout(b2);
    assert(rn_cell(t, b1, x, neg) && rn_cell(t, b2, x, neg));
    if b1 != b2 {
        let (lo, hi) = if b1 < b2 {
            (b1, b2)
        } else {
            (b2, b1)
        };
        hw_pk_proofs::layout(lo + 1);
        hw_pk_proofs::layout(hi - 1);
        hw_pk_proofs::adjacent(lo);
        hw_pk_proofs::adjacent(hi - 1);
        hw_pk_proofs::distance_to(lo, x);
        hw_pk_proofs::distance_to(lo + 1, x);
        hw_pk_proofs::distance_to(hi - 1, x);
        hw_pk_proofs::distance_to(hi, x);
        lemma_rat_compare(hw_pk_proofs::err(lo, x), hw_pk_proofs::err(lo + 1, x));
        lemma_rat_compare(hw_pk_proofs::err(hi, x), hw_pk_proofs::err(hi - 1, x));
        if lo + 1 < hi - 1 {
            hw_pk_proofs::magnitude_order(lo + 1, hi - 1);
        }
        assert(false);
    }
}

/// Extract `[ex2_pc .. stage2_pc)` plan & register disjointness facts (single reveal).
#[verifier::rlimit(25)]
pub(super) proof fn lemma_rescaling_ex2_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let geo = ctx.geo();
            let regs = &ctx.plan.regs;
            let pcs = ctx.plan.pcs;
            let lp = &ctx.plan.lp;
            let n_s = geo.s_reg_count() as int;
            let n_pack = n_s / 2;
            &&& spec_labels_unique(ctx.lines())
            &&& lp.lsc@.len() == 16 && lp.s_regs@.len() == n_s
            &&& tc_sum_and_pack_valid(
                ctx.lines(),
                regs,
                lp,
                pcs.sum_shfl0_pc as int,
                pcs.sum_shfl1_pc as int,
                pcs.pack_pc as int,
            )
            &&& pcs.stage2_pc as int == pcs.pack_pc as int + n_pack
            &&& (geo.backend == TcBackend::Wgmma ==> {
                &&& lp.is_diag_p is Some && pcs.sum_shfl0_pc as int == pcs.ex2_pc as int + 228
                &&& (forall|i: int|
                    #![trigger ctx.lines()[pcs.ex2_pc as int + 3 * i]]
                    0 <= i < 32 ==> {
                        let q = pcs.ex2_pc as int + 3 * i;
                        let sr = lp.s_regs@[i];
                        let mr = if (i % 4) < 2 {
                            regs.m0
                        } else {
                            regs.m1
                        };
                        &&& ctx.lines()[q] == (FlatPtxLine::Inst {
                            inst: KernelInst::SubRnF32 { dst_f: sr, lhs_f: sr, rhs_f: mr },
                        })
                        &&& ctx.lines()[q + 1] == (FlatPtxLine::Inst {
                            inst: KernelInst::MulRnF32 {
                                dst_f: sr,
                                lhs_f: sr,
                                rhs_f32: tc_inv_log2_op(),
                            },
                        })
                        &&& ctx.lines()[q + 2] == (FlatPtxLine::Inst {
                            inst: KernelInst::Ex2ApproxF32 { dst_f: sr, src_f: sr, ftz: true },
                        })
                    })
                &&& wgmma_mask_block_valid(
                    ctx.lines(),
                    regs,
                    lp,
                    pcs.ex2_pc as int + 96,
                    pcs.ex2_pc as int + 193,
                    0,
                )
                &&& ctx.lines()[pcs.ex2_pc as int + 194] == (FlatPtxLine::Inst {
                    inst: KernelInst::MovF32 {
                        dst_f: lp.f_sc[0],
                        src_f32: F32Operand::Bits { bits: 0 },
                    },
                })
                &&& ctx.lines()[pcs.ex2_pc as int + 195] == (FlatPtxLine::Inst {
                    inst: KernelInst::MovF32 {
                        dst_f: lp.f_sc[1],
                        src_f32: F32Operand::Bits { bits: 0 },
                    },
                })
                &&& (forall|i: int|
                    #![trigger ctx.lines()[pcs.ex2_pc as int + 196 + i]]
                    0 <= i < 32 ==> {
                        let acc = if (i % 4) < 2 {
                            lp.f_sc[0]
                        } else {
                            lp.f_sc[1]
                        };
                        ctx.lines()[pcs.ex2_pc as int + 196 + i] == (FlatPtxLine::Inst {
                            inst: KernelInst::AddRnF32 {
                                dst_f: acc,
                                lhs_f: acc,
                                rhs_f32: F32Operand::Reg { reg: lp.s_regs@[i] },
                            },
                        })
                    })
            })
            &&& (geo.backend == TcBackend::MmaSync ==> {
                &&& regs.row1_glob is Some && pcs.sum_shfl0_pc as int == pcs.ex2_pc as int + 112
                &&& ctx.lines()[pcs.ex2_pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::MovF32 {
                        dst_f: lp.f_sc[0],
                        src_f32: F32Operand::Bits { bits: 0 },
                    },
                })
                &&& ctx.lines()[pcs.ex2_pc as int + 1] == (FlatPtxLine::Inst {
                    inst: KernelInst::MovF32 {
                        dst_f: lp.f_sc[1],
                        src_f32: F32Operand::Bits { bits: 0 },
                    },
                })
                &&& (forall|i: int|
                    #![trigger mma_ex2_off(i)]
                    0 <= i < 16 ==> {
                        let p = pcs.ex2_pc as int + 2 + mma_ex2_off(i);
                        let c_off: u32 = (8 * (i / 4) + (i % 2)) as u32;
                        let j_r = if c_off == 0 {
                            lp.lsc@[0]
                        } else {
                            lp.lsc@[1]
                        };
                        let sp_pc = if c_off == 0 {
                            p + 3
                        } else {
                            p + 4
                        };
                        let row_r = if (i % 4) < 2 {
                            regs.row0_glob
                        } else {
                            regs.row1_glob->Some_0
                        };
                        let mr = if (i % 4) < 2 {
                            regs.m0
                        } else {
                            regs.m1
                        };
                        let acc = if (i % 4) < 2 {
                            lp.f_sc[0]
                        } else {
                            lp.f_sc[1]
                        };
                        let sr = lp.s_regs@[i];
                        &&& ctx.lines()[p] == (FlatPtxLine::Inst {
                            inst: KernelInst::SubRnF32 { dst_f: sr, lhs_f: sr, rhs_f: mr },
                        })
                        &&& ctx.lines()[p + 1] == (FlatPtxLine::Inst {
                            inst: KernelInst::MulRnF32 {
                                dst_f: sr,
                                lhs_f: sr,
                                rhs_f32: tc_inv_log2_op(),
                            },
                        })
                        &&& ctx.lines()[p + 2] == (FlatPtxLine::Inst {
                            inst: KernelInst::Ex2ApproxF32 { dst_f: sr, src_f: sr, ftz: true },
                        })
                        &&& (c_off > 0 ==> ctx.lines()[p + 3] == (FlatPtxLine::Inst {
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
                                a_f32: F32Operand::Bits { bits: 0 },
                                b_f: sr,
                                pred: lp.loop_p,
                            },
                        })
                        &&& ctx.lines()[sp_pc + 2] == (FlatPtxLine::Inst {
                            inst: KernelInst::AddRnF32 {
                                dst_f: acc,
                                lhs_f: acc,
                                rhs_f32: F32Operand::Reg { reg: sr },
                            },
                        })
                    })
            })
            &&& (forall|k: int|
                #![trigger lp.lsc@[k]]
                0 <= k < n_pack ==> {
                    let r = lp.lsc@[k];
                    &&& (r.id as int) < ctx.p.reg_r_count as int && !persist_r_ids(regs).contains(
                        r.id,
                    )
                    &&& !loop_state_r_ids(regs).contains(r.id)
                    &&& (geo.backend == TcBackend::MmaSync ==> r.id != lp.lsc@[14].id && r.id
                        != lp.lsc@[15].id)
                    &&& (forall|j: int| 0 <= j < n_pack && j != k ==> r.id != lp.lsc@[j].id)
                })
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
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
