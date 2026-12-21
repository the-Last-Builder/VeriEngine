//! Shared loop-structure specifications (header, KV ring prefetch, consumer
//! wait, rowwise max/rescale/sum/pack, and ring slot advance/latch) reused by
//! both Hopper (`Wgmma`) and Blackwell (`MmaSync`) two-stage verifiers.
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Exact bit patterns of rounded reciprocal-sqrt and reciprocal-ln(2) constants.
pub const TC_INV_SQRT_64: u32 = 0x3e00_0000;

pub const TC_INV_SQRT_128: u32 = 0x3db5_04f3;

pub const TC_INV_LOG2: u32 = 0x3fb8_aa3b;

pub const TC_NEG_16: u32 = 0xc180_0000;

/// Rounded `1/sqrt(D)` operand matching `geo.feat_dim`.
pub open spec fn tc_inv_sqrt_op(feat_dim: u32) -> F32Operand {
    if feat_dim == 64 {
        F32Operand::Rounded { value: Constant::InvSqrt { n: 64 }, bits: TC_INV_SQRT_64 }
    } else {
        F32Operand::Rounded { value: Constant::InvSqrt { n: 128 }, bits: TC_INV_SQRT_128 }
    }
}

/// Rounded `1/ln(2)` operand.
pub open spec fn tc_inv_log2_op() -> F32Operand {
    F32Operand::Rounded { value: Constant::InvLog { n: 2 }, bits: TC_INV_LOG2 }
}

/// Canonical `while (kv_j < kv_limit)` header (`hdr_pc .. hdr_pc + 3`) + latch
/// (`latch_pc .. exit_pc + 1`).
pub open spec fn tc_loop_bounds_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    hdr_pc: int,
    latch_pc: int,
    exit_pc: int,
) -> bool {
    &&& 0 <= hdr_pc && hdr_pc + 3 < latch_pc && latch_pc + 2 == exit_pc && exit_pc < lines.len()
    &&& match (
        lines[hdr_pc],
        lines[hdr_pc + 1],
        lines[hdr_pc + 2],
        lines[latch_pc],
        lines[latch_pc + 1],
        lines[exit_pc],
    ) {
        (
            FlatPtxLine::Label { id: hdr_lbl },
            FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: cp,
                    op: CmpOp::Lt,
                    lhs_r: iv,
                    rhs_u32: U32Operand::Reg { reg: lim },
                },
            },
            FlatPtxLine::BranchIf { pred: bp, negated: true, target_label: exit_lbl },
            FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: iv2,
                    lhs_r: iv3,
                    rhs_u32: U32Operand::Imm { val: step },
                },
            },
            FlatPtxLine::Branch { target_label: back_lbl },
            FlatPtxLine::Label { id: exit_lbl2 },
        ) => cp == lp.cond_pred && bp == lp.cond_pred && iv == regs.kv_j && lim == regs.kv_limit
            && iv2 == regs.kv_j && iv3 == regs.kv_j && step == geo.bc && back_lbl == hdr_lbl
            && exit_lbl2 == exit_lbl,
        _ => false,
    }
}

/// Leader-guarded producer prefetch (`body_pc .. pref_if_end + 1`) shared
/// identically across Hopper and Blackwell rings.
pub open spec fn tc_loop_prefetch_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    body_pc: int,
) -> bool {
    let lsc = lp.lsc@;
    let mb_pf = MbarTarget::AddrReg { addr: lsc[0] };
    let mb_pe = MbarTarget::AddrReg { addr: lsc[1] };
    let p_v0 = body_pc + 14;
    let p_tx = if geo.d_halves == 1 {
        p_v0
    } else {
        p_v0 + 4
    };
    &&& lsc.len() == 16
    &&& 0 <= body_pc && p_tx + 2 == lp.pref_if_end as int
    &&& lp.pref_inner_end as int == p_tx + 1
    &&& (lp.pref_if_end as int) < lines.len()
    &&& lines[body_pc] == (FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: lp.loop_p,
            op: CmpOp::Lt,
            lhs_r: regs.k_prod,
            rhs_u32: U32Operand::Reg { reg: regs.kv_limit },
        },
    })
    &&& if_block_bounds(lines, body_pc + 1, lp.pref_if_end as int, regs.is_leader)
    &&& if_block_bounds(lines, body_pc + 2, lp.pref_inner_end as int, lp.loop_p)
    &&& slot_bars_at(
        lines,
        body_pc + 3,
        lsc[0],
        lsc[1],
        regs.full_base,
        regs.empty_base,
        regs.p_slot,
    )
    &&& mbar_wait_loop_at(
        lines,
        body_pc + 6,
        mb_pe,
        ParityOperand::Reg { reg: regs.p_par },
        lp.loop_p,
    )
    &&& lines[body_pc + 9] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[2],
            lhs_r: regs.arena_base,
            rhs_u32: U32Operand::Imm { val: geo.kv_ring_off },
        },
    })
    &&& lines[body_pc + 10] == (FlatPtxLine::Inst {
        inst: KernelInst::MadLoU32 {
            dst_r: lsc[3],
            a_r: regs.p_slot,
            b_u32: U32Operand::Imm { val: geo.slot_stride },
            c_r: lsc[2],
        },
    })
    &&& lines[body_pc + 11] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[4],
            lhs_r: lsc[3],
            rhs_u32: U32Operand::Imm { val: geo.kv_tile_bytes },
        },
    })
    &&& tma_load_4d_at(
        lines,
        body_pc + 12,
        geo.k_map_id,
        regs.desc_k,
        lsc[3],
        regs.d0,
        regs.k_prod,
        regs.kv_head,
        regs.batch,
        mb_pf,
    )
    &&& tma_load_4d_at(
        lines,
        body_pc + 13,
        geo.v_map_id,
        regs.desc_v,
        lsc[4],
        regs.d0,
        regs.k_prod,
        regs.kv_head,
        regs.batch,
        mb_pf,
    )
    &&& (geo.d_halves == 2 ==> {
        let d64 = regs.d64->Some_0;
        &&& regs.d64 is Some
        &&& lines[p_v0] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: lsc[5],
                lhs_r: lsc[3],
                rhs_u32: U32Operand::Imm { val: geo.kv_half_bytes },
            },
        })
        &&& tma_load_4d_at(
            lines,
            p_v0 + 1,
            geo.k_map_id,
            regs.desc_k,
            lsc[5],
            d64,
            regs.k_prod,
            regs.kv_head,
            regs.batch,
            mb_pf,
        )
        &&& lines[p_v0 + 2] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: lsc[5],
                lhs_r: lsc[4],
                rhs_u32: U32Operand::Imm { val: geo.kv_half_bytes },
            },
        })
        &&& tma_load_4d_at(
            lines,
            p_v0 + 3,
            geo.v_map_id,
            regs.desc_v,
            lsc[5],
            d64,
            regs.k_prod,
            regs.kv_head,
            regs.batch,
            mb_pf,
        )
    })
    &&& lines[p_tx] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArriveExpectTx {
            target: mb_pf,
            tx_bytes: (2 * geo.kv_tile_bytes) as u32,
        },
    })
}

/// Consumer slot-wait + `ck`/`cv` SMEM pointer computation (`wait_pc .. wait_pc + 9`).
/// `ce` is stored in `lsc[15]`, `cv` in `lsc[14]`, and `ck` in `ck_r`.
pub open spec fn tc_loop_wait_full_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    wait_pc: int,
    ck_r: Reg32,
) -> bool {
    let lsc = lp.lsc@;
    &&& lsc.len() == 16
    &&& 0 <= wait_pc && wait_pc + 9 <= lines.len()
    &&& slot_bars_at(lines, wait_pc, lsc[0], lsc[15], regs.full_base, regs.empty_base, regs.c_slot)
    &&& mbar_wait_loop_at(
        lines,
        wait_pc + 3,
        MbarTarget::AddrReg { addr: lsc[0] },
        ParityOperand::Reg { reg: regs.c_par },
        lp.loop_p,
    )
    &&& lines[wait_pc + 6] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[1],
            lhs_r: regs.arena_base,
            rhs_u32: U32Operand::Imm { val: geo.kv_ring_off },
        },
    })
    &&& lines[wait_pc + 7] == (FlatPtxLine::Inst {
        inst: KernelInst::MadLoU32 {
            dst_r: ck_r,
            a_r: regs.c_slot,
            b_u32: U32Operand::Imm { val: geo.slot_stride },
            c_r: lsc[1],
        },
    })
    &&& lines[wait_pc + 8] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[14],
            lhs_r: ck_r,
            rhs_u32: U32Operand::Imm { val: geo.kv_tile_bytes },
        },
    })
}

/// Local row-max reduction across `s_regs[0..n_s]` (`n_s` ops starting at `pc`),
/// feeding `f_sc[0]` (row0) and `f_sc[1]` (row1).
pub open spec fn tc_local_max_valid(
    lines: Seq<FlatPtxLine>,
    s_regs: Seq<RegF32>,
    f_sc: [RegF32; 4],
    pc: int,
) -> bool {
    let n = s_regs.len();
    &&& n >= 4 && 0 <= pc && pc + n <= lines.len()
    &&& lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MovF32 { dst_f: f_sc[0], src_f32: F32Operand::Reg { reg: s_regs[0] } },
    })
    &&& lines[pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::MovF32 { dst_f: f_sc[1], src_f32: F32Operand::Reg { reg: s_regs[2] } },
    })
    &&& lines[pc + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::MaxF32 { dst_f: f_sc[0], lhs_f: f_sc[0], rhs_f: s_regs[1] },
    })
    &&& (forall|i: int|
        #![trigger lines[pc + i]]
        3 <= i < n ==> {
            let acc = if (i % 4) < 2 {
                f_sc[0]
            } else {
                f_sc[1]
            };
            lines[pc + i] == (FlatPtxLine::Inst {
                inst: KernelInst::MaxF32 { dst_f: acc, lhs_f: acc, rhs_f: s_regs[i] },
            })
        })
}

/// Shared 4-lane max shuffle + running max update + `alpha0/alpha1` + `l`/`O` rescale.
/// Starts at `max_shfl0_pc` and ends at `max_shfl0_pc + 20 + regs.o_regs.len()`.
pub open spec fn tc_max_and_rescale_valid(
    lines: Seq<FlatPtxLine>,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    max_shfl0_pc: int,
    max_shfl1_pc: int,
    rescale_pc: int,
) -> bool {
    let f = lp.f_sc;
    let il2 = tc_inv_log2_op();
    let o_len = regs.o_regs@.len();
    &&& 0 <= max_shfl0_pc
    &&& max_shfl1_pc == max_shfl0_pc + 4
    &&& rescale_pc == max_shfl0_pc + 8
    &&& rescale_pc + 12 + o_len <= lines.len()
    &&& shfl4_reduce_at(lines, max_shfl0_pc, true, f[0], f[2])
    &&& shfl4_reduce_at(lines, max_shfl1_pc, true, f[1], f[2])
    &&& lines[rescale_pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MaxF32 { dst_f: f[0], lhs_f: regs.m0, rhs_f: f[0] },
    })
    &&& lines[rescale_pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::MaxF32 { dst_f: f[1], lhs_f: regs.m1, rhs_f: f[1] },
    })
    &&& lines[rescale_pc + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::SubRnF32 { dst_f: f[2], lhs_f: regs.m0, rhs_f: f[0] },
    })
    &&& lines[rescale_pc + 3] == (FlatPtxLine::Inst {
        inst: KernelInst::MulRnF32 { dst_f: f[2], lhs_f: f[2], rhs_f32: il2 },
    })
    &&& lines[rescale_pc + 4] == (FlatPtxLine::Inst {
        inst: KernelInst::Ex2ApproxF32 { dst_f: f[2], src_f: f[2], ftz: true },
    })
    &&& lines[rescale_pc + 5] == (FlatPtxLine::Inst {
        inst: KernelInst::SubRnF32 { dst_f: f[3], lhs_f: regs.m1, rhs_f: f[1] },
    })
    &&& lines[rescale_pc + 6] == (FlatPtxLine::Inst {
        inst: KernelInst::MulRnF32 { dst_f: f[3], lhs_f: f[3], rhs_f32: il2 },
    })
    &&& lines[rescale_pc + 7] == (FlatPtxLine::Inst {
        inst: KernelInst::Ex2ApproxF32 { dst_f: f[3], src_f: f[3], ftz: true },
    })
    &&& lines[rescale_pc + 8] == (FlatPtxLine::Inst {
        inst: KernelInst::MovF32 { dst_f: regs.m0, src_f32: F32Operand::Reg { reg: f[0] } },
    })
    &&& lines[rescale_pc + 9] == (FlatPtxLine::Inst {
        inst: KernelInst::MovF32 { dst_f: regs.m1, src_f32: F32Operand::Reg { reg: f[1] } },
    })
    &&& lines[rescale_pc + 10] == (FlatPtxLine::Inst {
        inst: KernelInst::MulRnF32 {
            dst_f: regs.l0,
            lhs_f: regs.l0,
            rhs_f32: F32Operand::Reg { reg: f[2] },
        },
    })
    &&& lines[rescale_pc + 11] == (FlatPtxLine::Inst {
        inst: KernelInst::MulRnF32 {
            dst_f: regs.l1,
            lhs_f: regs.l1,
            rhs_f32: F32Operand::Reg { reg: f[3] },
        },
    })
    &&& (forall|oi: int|
        #![trigger lines[rescale_pc + 12 + oi]]
        0 <= oi < o_len ==> {
            let o_r = regs.o_regs@[oi];
            let alpha_r = if (oi % 4) < 2 {
                f[2]
            } else {
                f[3]
            };
            lines[rescale_pc + 12 + oi] == (FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: o_r,
                    lhs_f: o_r,
                    rhs_f32: F32Operand::Reg { reg: alpha_r },
                },
            })
        })
}

/// Shared 4-lane sum shuffle + `l0/l1` update + BF16x2 weight packing (`n_s/2` words in `lsc`).
pub open spec fn tc_sum_and_pack_valid(
    lines: Seq<FlatPtxLine>,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    sum_shfl0_pc: int,
    sum_shfl1_pc: int,
    pack_pc: int,
) -> bool {
    let f = lp.f_sc;
    let n_pack = lp.s_regs@.len() / 2;
    &&& lp.s_regs@.len() % 2 == 0 && n_pack <= lp.lsc@.len()
    &&& 0 <= sum_shfl0_pc
    &&& sum_shfl1_pc == sum_shfl0_pc + 5
    &&& pack_pc == sum_shfl0_pc + 10
    &&& pack_pc + n_pack <= lines.len()
    &&& shfl4_reduce_at(lines, sum_shfl0_pc, false, f[0], f[2])
    &&& lines[sum_shfl0_pc + 4] == (FlatPtxLine::Inst {
        inst: KernelInst::AddRnF32 {
            dst_f: regs.l0,
            lhs_f: regs.l0,
            rhs_f32: F32Operand::Reg { reg: f[0] },
        },
    })
    &&& shfl4_reduce_at(lines, sum_shfl1_pc, false, f[1], f[2])
    &&& lines[sum_shfl1_pc + 4] == (FlatPtxLine::Inst {
        inst: KernelInst::AddRnF32 {
            dst_f: regs.l1,
            lhs_f: regs.l1,
            rhs_f32: F32Operand::Reg { reg: f[1] },
        },
    })
    &&& (forall|r: int|
        #![trigger lines[pack_pc + r]]
        0 <= r < n_pack ==> lines[pack_pc + r] == (FlatPtxLine::Inst {
            inst: KernelInst::CvtRnBf16x2F32 {
                dst_r: lp.lsc@[r],
                hi_f: lp.s_regs@[2 * r + 1],
                lo_f: lp.s_regs@[2 * r],
            },
        }))
}

/// Shared ring slot advance (`c_slot/c_par`, `p_slot/p_par`, `k_prod += bc`, `11` lines).
pub open spec fn tc_loop_advance_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    adv_pc: int,
    latch_pc: int,
) -> bool {
    let lsc = lp.lsc@;
    &&& lsc.len() == 16
    &&& 0 <= adv_pc && adv_pc + 11 == latch_pc && latch_pc <= lines.len()
    &&& advance_slot_at(
        lines,
        adv_pc,
        geo.stages,
        lsc[0],
        lsc[1],
        lp.loop_p,
        regs.c_slot,
        regs.c_par,
    )
    &&& advance_slot_at(
        lines,
        adv_pc + 5,
        geo.stages,
        lsc[0],
        lsc[1],
        lp.loop_p,
        regs.p_slot,
        regs.p_par,
    )
    &&& lines[adv_pc + 10] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: regs.k_prod,
            lhs_r: regs.k_prod,
            rhs_u32: U32Operand::Imm { val: geo.bc },
        },
    })
}

} // verus!
