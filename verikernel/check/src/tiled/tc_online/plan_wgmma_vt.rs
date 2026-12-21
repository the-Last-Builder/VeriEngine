//! Cooperative V transpose strips, synchronization, and completion on Hopper.
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Exact PC offset of `j_tile in 0..4` inside one `V -> V_T` strip (`62` lines total).
pub open spec fn vt_jtile_off(j: int) -> int {
    if j == 0 {
        0
    } else {
        14 + 16 * (j - 1)
    }
}

/// Exact single strip of Hopper cooperative `V -> V_T` transpose (`7 + 62` lines after `strip_r`).
pub open spec fn vt_strip_valid(
    lines: Seq<FlatPtxLine>,
    regs: &TcRegs,
    lsc: Seq<Reg32>,
    strip_r: Reg32,
    pc: int,
) -> bool {
    let vals = [lsc[0], lsc[1], lsc[2], lsc[3]];
    &&& lsc.len() == 16 && regs.dst_row_lane is Some && regs.dst_col_lane is Some
    &&& 0 <= pc && pc + 69 <= lines.len()
    &&& lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::ShlB32 { dst_r: lsc[12], src_r: strip_r, shift: 4 },
    })
    &&& lines[pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[6],
            lhs_r: lsc[12],
            rhs_u32: U32Operand::Reg { reg: regs.dst_row_lane->Some_0 },
        },
    })
    &&& lines[pc + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::ShrU32 { dst_r: lsc[12], src_r: strip_r, shift: 2 },
    })
    &&& lines[pc + 3] == (FlatPtxLine::Inst {
        inst: KernelInst::MadLoU32 {
            dst_r: lsc[4],
            a_r: lsc[12],
            b_u32: U32Operand::Imm { val: 8192 },
            c_r: lsc[14],
        },
    })
    &&& lines[pc + 4] == (FlatPtxLine::Inst {
        inst: KernelInst::AndB32 { dst_r: lsc[12], src_r: strip_r, mask: 3 },
    })
    &&& lines[pc + 5] == (FlatPtxLine::Inst {
        inst: KernelInst::ShlB32 { dst_r: lsc[12], src_r: lsc[12], shift: 5 },
    })
    &&& lines[pc + 6] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[5],
            lhs_r: lsc[12],
            rhs_u32: U32Operand::Reg { reg: regs.col_lane },
        },
    })
    &&& (forall|j: int|
        #![trigger vt_jtile_off(j)]
        0 <= j < 4 ==> {
            let p = pc + 7 + vt_jtile_off(j);
            let src_row = if j == 0 {
                regs.lane_lo16
            } else {
                lsc[8]
            };
            let swz0 = if j == 0 {
                p
            } else {
                p + 1
            };
            let dst_col = if j == 0 {
                regs.dst_col_lane->Some_0
            } else {
                lsc[8]
            };
            let swz1 = if j == 0 {
                swz0 + 7
            } else {
                swz0 + 8
            };
            &&& (j > 0 ==> lines[p] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[8],
                    lhs_r: regs.lane_lo16,
                    rhs_u32: U32Operand::Imm { val: (16 * j) as u32 },
                },
            }))
            &&& swizzled_xor128b_at(lines, swz0, lsc[7], lsc[9], lsc[10], lsc[4], src_row, lsc[5])
            &&& ldm4_at(lines, swz0 + 6, vals, lsc[7], false)
            &&& (j > 0 ==> lines[swz0 + 7] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[8],
                    lhs_r: regs.dst_col_lane->Some_0,
                    rhs_u32: U32Operand::Imm { val: (32 * j) as u32 },
                },
            }))
            &&& swizzled_xor128b_at(lines, swz1, lsc[7], lsc[9], lsc[10], lsc[13], lsc[6], dst_col)
            &&& stm4_at(lines, swz1 + 6, lsc[7], vals, true)
        })
}

/// Complete Hopper `V -> V_T` transpose block + fence + bar_sync + wgmma_wait(0) + arrive(ce).
pub open spec fn wgmma_vt_block_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    after_s1_pc: int,
    arrive_ce_pc: int,
) -> bool {
    let lsc = lp.lsc@;
    let spw: int = if geo.feat_dim == 128 && geo.n_wgs == 1 {
        2
    } else {
        1
    };
    let vt0 = lp.vt_start_pc as int;
    &&& !(geo.n_wgs == 2 && geo.feat_dim == 64)
    &&& lsc.len() == 16 && regs.gwarp is Some
    &&& (if geo.n_wgs == 2 {
        lp.vt_bar_pre_pc == Some(after_s1_pc as usize) && vt0 == after_s1_pc + 1 && 0 <= after_s1_pc
            < lines.len() && lines[after_s1_pc] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    } else {
        lp.vt_bar_pre_pc is None && vt0 == after_s1_pc
    })
    &&& 0 <= vt0 && vt0 < lines.len()
    &&& lines[vt0] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[13],
            lhs_r: regs.arena_base,
            rhs_u32: U32Operand::Imm { val: geo.vt_off },
        },
    })
    &&& (if spw == 1 {
        vt_strip_valid(lines, regs, lsc, regs.gwarp->Some_0, vt0 + 1) && lp.vt_fence_pc as int
            == vt0 + 70
    } else {
        &&& vt0 + 142 < lines.len()
        &&& lines[vt0 + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MulLoU32 {
                dst_r: lsc[11],
                lhs_r: regs.gwarp->Some_0,
                rhs_u32: U32Operand::Imm { val: 2 },
            },
        })
        &&& vt_strip_valid(lines, regs, lsc, lsc[11], vt0 + 2)
        &&& lines[vt0 + 71] == (FlatPtxLine::Inst {
            inst: KernelInst::MulLoU32 {
                dst_r: lsc[11],
                lhs_r: regs.gwarp->Some_0,
                rhs_u32: U32Operand::Imm { val: 2 },
            },
        })
        &&& lines[vt0 + 72] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: lsc[11],
                lhs_r: lsc[11],
                rhs_u32: U32Operand::Imm { val: 1 },
            },
        })
        &&& vt_strip_valid(lines, regs, lsc, lsc[11], vt0 + 73)
        &&& lp.vt_fence_pc as int == vt0 + 142
    })
    &&& lp.vt_bar_post_pc as int == lp.vt_fence_pc as int + 1
    &&& lp.wgmma_wait_s1_pc as int == lp.vt_fence_pc as int + 2
    &&& arrive_ce_pc == lp.vt_fence_pc as int + 3
    &&& arrive_ce_pc < lines.len()
    &&& lines[lp.vt_fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceProxyAsyncSharedCta,
    })
    &&& lines[lp.vt_bar_post_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& lines[lp.wgmma_wait_s1_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
    })
    &&& lines[arrive_ce_pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr: lsc[15] } },
    })
}

} // verus!
