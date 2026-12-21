//! Matcher for a cooperative V transpose strip on Hopper.
use super::plan_pat::*;
use super::plan_pat_exec::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

pub fn match_vt_strip(
    lines: &Vec<FlatPtxLine>,
    regs: &TcRegs,
    lsc: &Vec<Reg32>,
    strip_r: Reg32,
    pc: usize,
) -> (ok: bool)
    ensures
        ok ==> vt_strip_valid(lines@, regs, lsc@, strip_r, pc as int),
{
    let (Some(drl), Some(dcl)) = (regs.dst_row_lane, regs.dst_col_lane) else {
        return false;
    };
    if lsc.len() != 16 || pc > lines.len() || lines.len() - pc < 69 {
        return false;
    }
    let vals = [lsc[0], lsc[1], lsc[2], lsc[3]];
    let ok_h =
        matches!(&lines[pc], FlatPtxLine::Inst { inst: KernelInst::ShlB32 { dst_r, src_r, shift: 4 } }
            if dst_r.id == lsc[12].id && src_r.id == strip_r.id)
        && matches!(&lines[pc + 1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } } }
            if dst_r.id == lsc[6].id && lhs_r.id == lsc[12].id && reg.id == drl.id)
        && matches!(&lines[pc + 2], FlatPtxLine::Inst { inst: KernelInst::ShrU32 { dst_r, src_r, shift: 2 } }
            if dst_r.id == lsc[12].id && src_r.id == strip_r.id)
        && matches!(&lines[pc + 3], FlatPtxLine::Inst { inst: KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val: 8192 }, c_r } }
            if dst_r.id == lsc[4].id && a_r.id == lsc[12].id && c_r.id == lsc[14].id)
        && matches!(&lines[pc + 4], FlatPtxLine::Inst { inst: KernelInst::AndB32 { dst_r, src_r, mask: 3 } }
            if dst_r.id == lsc[12].id && src_r.id == strip_r.id)
        && matches!(&lines[pc + 5], FlatPtxLine::Inst { inst: KernelInst::ShlB32 { dst_r, src_r, shift: 5 } }
            if dst_r.id == lsc[12].id && src_r.id == lsc[12].id)
        && matches!(&lines[pc + 6], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } } }
            if dst_r.id == lsc[5].id && lhs_r.id == lsc[12].id && reg.id == regs.col_lane.id);
    if !ok_h {
        return false;
    }
    let mut j: usize = 0;
    while j < 4
        invariant
            j <= 4,
            lsc@.len() == 16,
            regs.dst_row_lane == Some(drl),
            regs.dst_col_lane == Some(dcl),
            vals == [lsc@[0], lsc@[1], lsc@[2], lsc@[3]],
            pc as int + 69 <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger vt_jtile_off(k)]
                0 <= k < j as int ==> {
                    let p = pc as int + 7 + vt_jtile_off(k);
                    let src_row = if k == 0 {
                        regs.lane_lo16
                    } else {
                        lsc@[8]
                    };
                    let swz0 = if k == 0 {
                        p
                    } else {
                        p + 1
                    };
                    let dst_col = if k == 0 {
                        dcl
                    } else {
                        lsc@[8]
                    };
                    let swz1 = if k == 0 {
                        swz0 + 7
                    } else {
                        swz0 + 8
                    };
                    &&& (k > 0 ==> lines@[p] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: lsc@[8],
                            lhs_r: regs.lane_lo16,
                            rhs_u32: U32Operand::Imm { val: (16 * k) as u32 },
                        },
                    }))
                    &&& swizzled_xor128b_at(
                        lines@,
                        swz0,
                        lsc@[7],
                        lsc@[9],
                        lsc@[10],
                        lsc@[4],
                        src_row,
                        lsc@[5],
                    )
                    &&& ldm4_at(lines@, swz0 + 6, vals, lsc@[7], false)
                    &&& (k > 0 ==> lines@[swz0 + 7] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: lsc@[8],
                            lhs_r: dcl,
                            rhs_u32: U32Operand::Imm { val: (32 * k) as u32 },
                        },
                    }))
                    &&& swizzled_xor128b_at(
                        lines@,
                        swz1,
                        lsc@[7],
                        lsc@[9],
                        lsc@[10],
                        lsc@[13],
                        lsc@[6],
                        dst_col,
                    )
                    &&& stm4_at(lines@, swz1 + 6, lsc@[7], vals, true)
                },
        decreases 4 - j,
    {
        let off: usize = if j == 0 {
            0
        } else {
            14 + 16 * (j - 1)
        };
        let p = pc + 7 + off;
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
            dcl
        } else {
            lsc[8]
        };
        let swz1 = if j == 0 {
            swz0 + 7
        } else {
            swz0 + 8
        };
        let ok = (j == 0
            || matches!(&lines[p], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lsc[8].id && lhs_r.id == regs.lane_lo16.id && *val == (16 * j) as u32))
            && match_swizzled_xor128b(lines, swz0, lsc[7], lsc[9], lsc[10], lsc[4], src_row, lsc[5])
            && (j == 0
            || matches!(&lines[swz0 + 7], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lsc[8].id && lhs_r.id == dcl.id && *val == (32 * j) as u32))
            && match_swizzled_xor128b(
            lines,
            swz1,
            lsc[7],
            lsc[9],
            lsc[10],
            lsc[13],
            lsc[6],
            dst_col,
        );
        let ok_ld = match &lines[swz0 + 6] {
            FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans: false },
            } if addr_r.id == lsc[7].id && dst_r4[0].id == vals[0].id && dst_r4[1].id == vals[1].id
                && dst_r4[2].id == vals[2].id && dst_r4[3].id == vals[3].id => {
                proof {
                    assert(dst_r4@ =~= vals@);
                }
                true
            },
            _ => false,
        };
        let ok_st = match &lines[swz1 + 6] {
            FlatPtxLine::Inst {
                inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: true },
            } if addr_r.id == lsc[7].id && vals_r4[0].id == vals[0].id && vals_r4[1].id
                == vals[1].id && vals_r4[2].id == vals[2].id && vals_r4[3].id == vals[3].id => {
                proof {
                    assert(vals_r4@ =~= vals@);
                }
                true
            },
            _ => false,
        };
        if !ok || !ok_ld || !ok_st {
            return false;
        }
        j += 1;
    }
    true
}

} // verus!
