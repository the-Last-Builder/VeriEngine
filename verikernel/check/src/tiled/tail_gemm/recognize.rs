//! Decoding a pattern is sufficient for opcode and operand equality.
use super::grid::*;
use super::op::Op;
use verikernel_model::launch::CmpOp;

verus! {

fn same_special(a: SpecialReg, b: SpecialReg) -> (ok: bool)
    ensures
        ok ==> a == b,
{
    matches!((a, b),
        (SpecialReg::CtaIdX, SpecialReg::CtaIdX)
        | (SpecialReg::CtaIdY, SpecialReg::CtaIdY)
        | (SpecialReg::CtaIdZ, SpecialReg::CtaIdZ)
        | (SpecialReg::TidX, SpecialReg::TidX)
        | (SpecialReg::TidY, SpecialReg::TidY)
        | (SpecialReg::TidZ, SpecialReg::TidZ))
}

impl Op {
    pub(crate) fn matches(self, lines: &[FlatPtxLine], pc: usize) -> (ok: bool)
        ensures
            ok ==> self.at(lines@, pc as int),
    {
        if pc >= lines.len() {
            return false;
        }
        match (self, &lines[pc]) {
            (
                Op::Param(d, q),
                FlatPtxLine::Inst { inst: KernelInst::LoadParamU32 { dst_r: x0, param_id: x1 } },
            ) => d == x0.id && q == *x1,
            (
                Op::Pointer(d, q),
                FlatPtxLine::Inst { inst: KernelInst::LoadParamU64 { dst_rd: x0, param_id: x1 } },
            ) => d == x0.id && q == *x1,
            (
                Op::Special(d, s),
                FlatPtxLine::Inst { inst: KernelInst::ReadSpecial { dst_r: x0, reg: x1 } },
            ) => d == x0.id && same_special(s, *x1),
            (
                Op::Imm(d, v),
                FlatPtxLine::Inst {
                    inst: KernelInst::MovU32 { dst_r: x0, src_u32: U32Operand::Imm { val: x1 } },
                },
            ) => d == x0.id && v == *x1,
            (
                Op::Mad(d, a, b, c),
                FlatPtxLine::Inst {
                    inst: KernelInst::MadLoU32 {
                        dst_r: x0,
                        a_r: x1,
                        b_u32: U32Operand::Reg { reg: x2 },
                        c_r: x3,
                    },
                },
            ) => d == x0.id && a == x1.id && b == x2.id && c == x3.id,
            (
                Op::Stride(d, a, b, c),
                FlatPtxLine::Inst {
                    inst: KernelInst::MadLoU32 {
                        dst_r: x0,
                        a_r: x1,
                        b_u32: U32Operand::Imm { val: x2 },
                        c_r: x3,
                    },
                },
            ) => d == x0.id && a == x1.id && b == *x2 && c == x3.id,
            (
                Op::Inc(d, a, v),
                FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: x0,
                        lhs_r: x1,
                        rhs_u32: U32Operand::Imm { val: x2 },
                    },
                },
            ) => d == x0.id && a == x1.id && v == *x2,
            (
                Op::Wide(d, a, v),
                FlatPtxLine::Inst {
                    inst: KernelInst::MulWideU32 {
                        dst_rd: x0,
                        lhs_r: x1,
                        rhs_u32: U32Operand::Imm { val: x2 },
                    },
                },
            ) => d == x0.id && a == x1.id && v == *x2,
            (
                Op::AddPtr(d, a, b),
                FlatPtxLine::Inst {
                    inst: KernelInst::AddU64 { dst_rd: x0, lhs_rd: x1, rhs_rd: x2 },
                },
            ) => d == x0.id && a == x1.id && b == x2.id,
            (
                Op::Lt(d, a, b),
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p: x0,
                        lhs_r: x1,
                        rhs_u32: U32Operand::Reg { reg: x2 },
                        op: CmpOp::Lt,
                    },
                },
            ) => d == x0.id && a == x1.id && b == x2.id,
            (
                Op::Add(d, a, b),
                FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: x0,
                        lhs_r: x1,
                        rhs_u32: U32Operand::Reg { reg: x2 },
                    },
                },
            ) => d == x0.id && a == x1.id && b == x2.id,
            (
                Op::Sub(d, a, b),
                FlatPtxLine::Inst {
                    inst: KernelInst::SubU32 {
                        dst_r: x0,
                        lhs_r: x1,
                        rhs_u32: U32Operand::Reg { reg: x2 },
                    },
                },
            ) => d == x0.id && a == x1.id && b == x2.id,
            (
                Op::Min(d, a, b),
                FlatPtxLine::Inst { inst: KernelInst::MinU32 { dst_r: x0, lhs_r: x1, rhs_r: x2 } },
            ) => d == x0.id && a == x1.id && b == x2.id,
            (
                Op::Shift(d, a, b),
                FlatPtxLine::Inst { inst: KernelInst::ShrU32 { dst_r: x0, src_r: x1, shift: x2 } },
            ) => d == x0.id && a == x1.id && b == *x2,
            (
                Op::Mask(d, a, b),
                FlatPtxLine::Inst { inst: KernelInst::AndB32 { dst_r: x0, src_r: x1, mask: x2 } },
            ) => d == x0.id && a == x1.id && b == *x2,
            (
                Op::Below(d, a, b),
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p: x0,
                        lhs_r: x1,
                        rhs_u32: U32Operand::Imm { val: x2 },
                        op: CmpOp::Lt,
                    },
                },
            ) => d == x0.id && a == x1.id && b == *x2,
            (
                Op::Const(d, v),
                FlatPtxLine::Inst {
                    inst: KernelInst::MovF32 { dst_f: x0, src_f32: F32Operand::Bits { bits: x1 } },
                },
            ) => d == x0.id && v == *x1,
            (
                Op::Read(d, a),
                FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { dst_f: x0, addr_rd: x1 } },
            ) => d == x0.id && a == x1.id,
            (
                Op::Bf16(d, a),
                FlatPtxLine::Inst {
                    inst: KernelInst::LdGlobalBf16ToF32 {
                        dst_f: x0,
                        addr_rd: x1,
                        tmp_h: Reg16 { id: 0 },
                    },
                },
            ) => d == x0.id && a == x1.id,
            (
                Op::Write(a, d),
                FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd: x0, val_f: x1 } },
            ) => a == x0.id && d == x1.id,
            (
                Op::ReadInt(d, a),
                FlatPtxLine::Inst { inst: KernelInst::LdGlobalU32 { dst_r: x0, addr_rd: x1 } },
            ) => d == x0.id && a == x1.id,
            (
                Op::Plus(d, a, b),
                FlatPtxLine::Inst {
                    inst: KernelInst::AddRnF32 {
                        dst_f: x0,
                        lhs_f: x1,
                        rhs_f32: F32Operand::Reg { reg: x2 },
                    },
                },
            ) => d == x0.id && a == x1.id && b == x2.id,
            (
                Op::Fma(d, a, b, c),
                FlatPtxLine::Inst {
                    inst: KernelInst::FmaRnF32 { dst_f: x0, a_f: x1, b_f: x2, c_f: x3 },
                },
            ) => d == x0.id && a == x1.id && b == x2.id && c == x3.id,
            (
                Op::Diff(d, a, b),
                FlatPtxLine::Inst {
                    inst: KernelInst::SubRnF32 { dst_f: x0, lhs_f: x1, rhs_f: x2 },
                },
            ) => d == x0.id && a == x1.id && b == x2.id,
            (
                Op::Max(d, a, b),
                FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f: x0, lhs_f: x1, rhs_f: x2 } },
            ) => d == x0.id && a == x1.id && b == x2.id,
            (
                Op::Product(d, a, b),
                FlatPtxLine::Inst {
                    inst: KernelInst::MulRnF32 {
                        dst_f: x0,
                        lhs_f: x1,
                        rhs_f32: F32Operand::Reg { reg: x2 },
                    },
                },
            ) => d == x0.id && a == x1.id && b == x2.id,
            (
                Op::Log2E(d, a),
                FlatPtxLine::Inst {
                    inst: KernelInst::MulRnF32 {
                        dst_f: x0,
                        lhs_f: x1,
                        rhs_f32: F32Operand::Rounded {
                            value: Constant::InvLog { n: 2 },
                            bits: 0x3fb8aa3b,
                        },
                    },
                },
            ) => d == x0.id && a == x1.id,
            (
                Op::InvRoot(d, a),
                FlatPtxLine::Inst {
                    inst: KernelInst::MulRnF32 {
                        dst_f: x0,
                        lhs_f: x1,
                        rhs_f32: F32Operand::Rounded {
                            value: Constant::InvSqrt { n: 128 },
                            bits: 0x3db504f3,
                        },
                    },
                },
            ) => d == x0.id && a == x1.id,
            (
                Op::Exp2(d, a),
                FlatPtxLine::Inst {
                    inst: KernelInst::Ex2ApproxF32 { dst_f: x0, src_f: x1, ftz: true },
                },
            ) => d == x0.id && a == x1.id,
            (
                Op::Rcp(d, a),
                FlatPtxLine::Inst { inst: KernelInst::RcpApproxFtzF32 { dst_f: x0, src_f: x1 } },
            ) => d == x0.id && a == x1.id,
            (
                Op::Unless(p, l),
                FlatPtxLine::BranchIf { pred: x0, target_label: x1, negated: true },
            ) => p == x0.id && l == *x1,
            (Op::Goto(l), FlatPtxLine::Branch { target_label: x0 }) => l == *x0,
            (Op::Label(l), FlatPtxLine::Label { id: x0 }) => l == *x0,
            (Op::Return, FlatPtxLine::Ret) => true,
            _ => false,
        }
    }
}

} // verus!
