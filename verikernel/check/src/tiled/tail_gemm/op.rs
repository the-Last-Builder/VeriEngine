//! Register-level patterns for the scalar instruction subset.
//! Every accepted line fixes all operands, including branch polarity,
//! the BF16 conversion scratch register and rounding mode.
use super::grid::*;
use verikernel_model::launch::CmpOp;

verus! {

pub open spec fn r(id: u32) -> Reg32 {
    Reg32 { id }
}

pub open spec fn rd(id: u32) -> Reg64 {
    Reg64 { id }
}

pub open spec fn f(id: u32) -> RegF32 {
    RegF32 { id }
}

#[derive(Clone, Copy)]
pub enum Op {
    Param(u32, u32),
    Pointer(u32, u32),
    Special(u32, SpecialReg),
    Imm(u32, u32),
    Mad(u32, u32, u32, u32),
    Stride(u32, u32, u32, u32),
    Inc(u32, u32, u32),
    Wide(u32, u32, u32),
    AddPtr(u32, u32, u32),
    Lt(u32, u32, u32),
    Add(u32, u32, u32),
    Sub(u32, u32, u32),
    Min(u32, u32, u32),
    Shift(u32, u32, u32),
    Mask(u32, u32, u32),
    Below(u32, u32, u32),
    Const(u32, u32),
    Read(u32, u32),
    Bf16(u32, u32),
    Write(u32, u32),
    ReadInt(u32, u32),
    Plus(u32, u32, u32),
    Fma(u32, u32, u32, u32),
    Diff(u32, u32, u32),
    Max(u32, u32, u32),
    Product(u32, u32, u32),
    Log2E(u32, u32),
    InvRoot(u32, u32),
    Exp2(u32, u32),
    Rcp(u32, u32),
    Unless(u32, u32),
    Goto(u32),
    Label(u32),
    Return,
}

impl Op {
    pub open spec fn line(self) -> FlatPtxLine {
        match self {
            Op::Param(d, q) => FlatPtxLine::Inst {
                inst: KernelInst::LoadParamU32 { dst_r: r(d), param_id: q },
            },
            Op::Pointer(d, q) => FlatPtxLine::Inst {
                inst: KernelInst::LoadParamU64 { dst_rd: rd(d), param_id: q },
            },
            Op::Special(d, s) => FlatPtxLine::Inst {
                inst: KernelInst::ReadSpecial { dst_r: r(d), reg: s },
            },
            Op::Imm(d, v) => FlatPtxLine::Inst {
                inst: KernelInst::MovU32 { dst_r: r(d), src_u32: U32Operand::Imm { val: v } },
            },
            Op::Mad(d, a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::MadLoU32 {
                    dst_r: r(d),
                    a_r: r(a),
                    b_u32: U32Operand::Reg { reg: r(b) },
                    c_r: r(c),
                },
            },
            Op::Stride(d, a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::MadLoU32 {
                    dst_r: r(d),
                    a_r: r(a),
                    b_u32: U32Operand::Imm { val: b },
                    c_r: r(c),
                },
            },
            Op::Inc(d, a, v) => FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: r(d),
                    lhs_r: r(a),
                    rhs_u32: U32Operand::Imm { val: v },
                },
            },
            Op::Wide(d, a, v) => FlatPtxLine::Inst {
                inst: KernelInst::MulWideU32 {
                    dst_rd: rd(d),
                    lhs_r: r(a),
                    rhs_u32: U32Operand::Imm { val: v },
                },
            },
            Op::AddPtr(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::AddU64 { dst_rd: rd(d), lhs_rd: rd(a), rhs_rd: rd(b) },
            },
            Op::Lt(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: Pred { id: d },
                    lhs_r: r(a),
                    rhs_u32: U32Operand::Reg { reg: r(b) },
                    op: CmpOp::Lt,
                },
            },
            Op::Add(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: r(d),
                    lhs_r: r(a),
                    rhs_u32: U32Operand::Reg { reg: r(b) },
                },
            },
            Op::Sub(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::SubU32 {
                    dst_r: r(d),
                    lhs_r: r(a),
                    rhs_u32: U32Operand::Reg { reg: r(b) },
                },
            },
            Op::Min(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::MinU32 { dst_r: r(d), lhs_r: r(a), rhs_r: r(b) },
            },
            Op::Shift(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::ShrU32 { dst_r: r(d), src_r: r(a), shift: b },
            },
            Op::Mask(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::AndB32 { dst_r: r(d), src_r: r(a), mask: b },
            },
            Op::Below(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: Pred { id: d },
                    lhs_r: r(a),
                    rhs_u32: U32Operand::Imm { val: b },
                    op: CmpOp::Lt,
                },
            },
            Op::Const(d, v) => FlatPtxLine::Inst {
                inst: KernelInst::MovF32 { dst_f: f(d), src_f32: F32Operand::Bits { bits: v } },
            },
            Op::Read(d, a) => FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalF32 { dst_f: f(d), addr_rd: rd(a) },
            },
            Op::Bf16(d, a) => FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalBf16ToF32 {
                    dst_f: f(d),
                    addr_rd: rd(a),
                    tmp_h: Reg16 { id: 0 },
                },
            },
            Op::Write(a, d) => FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32 { addr_rd: rd(a), val_f: f(d) },
            },
            Op::ReadInt(d, a) => FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalU32 { dst_r: r(d), addr_rd: rd(a) },
            },
            Op::Plus(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::AddRnF32 {
                    dst_f: f(d),
                    lhs_f: f(a),
                    rhs_f32: F32Operand::Reg { reg: f(b) },
                },
            },
            Op::Fma(d, a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::FmaRnF32 { dst_f: f(d), a_f: f(a), b_f: f(b), c_f: f(c) },
            },
            Op::Diff(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::SubRnF32 { dst_f: f(d), lhs_f: f(a), rhs_f: f(b) },
            },
            Op::Max(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::MaxF32 { dst_f: f(d), lhs_f: f(a), rhs_f: f(b) },
            },
            Op::Product(d, a, b) => FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: f(d),
                    lhs_f: f(a),
                    rhs_f32: F32Operand::Reg { reg: f(b) },
                },
            },
            Op::Log2E(d, a) => FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: f(d),
                    lhs_f: f(a),
                    rhs_f32: F32Operand::Rounded {
                        value: Constant::InvLog { n: 2 },
                        bits: 0x3fb8aa3b,
                    },
                },
            },
            Op::InvRoot(d, a) => FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: f(d),
                    lhs_f: f(a),
                    rhs_f32: F32Operand::Rounded {
                        value: Constant::InvSqrt { n: 128 },
                        bits: 0x3db504f3,
                    },
                },
            },
            Op::Exp2(d, a) => FlatPtxLine::Inst {
                inst: KernelInst::Ex2ApproxF32 { dst_f: f(d), src_f: f(a), ftz: true },
            },
            Op::Rcp(d, a) => FlatPtxLine::Inst {
                inst: KernelInst::RcpApproxFtzF32 { dst_f: f(d), src_f: f(a) },
            },
            Op::Unless(p, l) => FlatPtxLine::BranchIf {
                pred: Pred { id: p },
                target_label: l,
                negated: true,
            },
            Op::Goto(l) => FlatPtxLine::Branch { target_label: l },
            Op::Label(l) => FlatPtxLine::Label { id: l },
            Op::Return => FlatPtxLine::Ret,
        }
    }

    pub open spec fn at(self, lines: Seq<FlatPtxLine>, pc: int) -> bool {
        0 <= pc < lines.len() && lines[pc] == self.line()
    }
}

} // verus!
