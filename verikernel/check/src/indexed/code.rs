//! The register and immediate operands used by the supported instruction
//! sequences. The checker compares these directly with the lowered PTX IR.
use super::*;
use verikernel_model::launch::CmpOp;
verus! {

#[derive(Copy, Clone)]
pub enum Op {
    Ptr(u32, u32),
    Dim(u32, u32),
    Coord(u32, SpecialReg),
    Mov(u32, u32),
    AddImm(u32, u32, u32),
    Mad(u32, u32, u32, u32),
    MadReg(u32, u32, u32, u32),
    Shift(u32, u32, u32),
    Mask(u32, u32, u32),
    Wide(u32, u32, u32),
    Plus(u32, u32, u32),
    Compare(u32, CmpOp, u32, u32),
    Limit(u32, CmpOp, u32, u32),
    LoadIndex(u32, u32),
    Load(u32, u32),
    Store(u32, u32),
    Widen(u32, u32, u32),
    Narrow(u32, u32, u32),
    Choose(u32, u32, u32, u32),
    Float(u32, u32),
    AddF(u32, u32, u32),
    MulF(u32, u32, u32),
    ScaleF(u32, u32, u32),
    Fma(u32, u32, u32, u32),
    Max(u32, u32, u32),
    Log2Scale(u32, u32),
    Exp2(u32, u32),
    Rcp(u32, u32),
    Rsqrt(u32, u32),
    Shuffle(u32, u32, u32),
    Label(u32),
    Jump(u32),
    Test(u32, bool, u32),
    Ret,
}

impl Op {
    pub open spec fn line(self) -> FlatPtxLine {
        match self {
            Op::Ptr(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::LoadParamU64 { dst_rd: Reg64 { id: a }, param_id: b },
            },
            Op::Dim(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::LoadParamU32 { dst_r: Reg32 { id: a }, param_id: b },
            },
            Op::Coord(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::ReadSpecial { dst_r: Reg32 { id: a }, reg: b },
            },
            Op::Mov(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::MovU32 {
                    dst_r: Reg32 { id: a },
                    src_u32: U32Operand::Imm { val: b },
                },
            },
            Op::AddImm(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: Reg32 { id: a },
                    lhs_r: Reg32 { id: b },
                    rhs_u32: U32Operand::Imm { val: c },
                },
            },
            Op::Mad(a, b, c, d) => FlatPtxLine::Inst {
                inst: KernelInst::MadLoU32 {
                    dst_r: Reg32 { id: a },
                    a_r: Reg32 { id: b },
                    b_u32: U32Operand::Imm { val: c },
                    c_r: Reg32 { id: d },
                },
            },
            Op::MadReg(a, b, c, d) => FlatPtxLine::Inst {
                inst: KernelInst::MadLoU32 {
                    dst_r: Reg32 { id: a },
                    a_r: Reg32 { id: b },
                    b_u32: U32Operand::Reg { reg: Reg32 { id: c } },
                    c_r: Reg32 { id: d },
                },
            },
            Op::Shift(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::ShrU32 {
                    dst_r: Reg32 { id: a },
                    src_r: Reg32 { id: b },
                    shift: c,
                },
            },
            Op::Mask(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::AndB32 {
                    dst_r: Reg32 { id: a },
                    src_r: Reg32 { id: b },
                    mask: c,
                },
            },
            Op::Wide(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::MulWideU32 {
                    dst_rd: Reg64 { id: a },
                    lhs_r: Reg32 { id: b },
                    rhs_u32: U32Operand::Imm { val: c },
                },
            },
            Op::Plus(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::AddU64 {
                    dst_rd: Reg64 { id: a },
                    lhs_rd: Reg64 { id: b },
                    rhs_rd: Reg64 { id: c },
                },
            },
            Op::Compare(a, b, c, d) => FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: Pred { id: a },
                    op: b,
                    lhs_r: Reg32 { id: c },
                    rhs_u32: U32Operand::Reg { reg: Reg32 { id: d } },
                },
            },
            Op::Limit(a, b, c, d) => FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: Pred { id: a },
                    op: b,
                    lhs_r: Reg32 { id: c },
                    rhs_u32: U32Operand::Imm { val: d },
                },
            },
            Op::LoadIndex(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalU32 { dst_r: Reg32 { id: a }, addr_rd: Reg64 { id: b } },
            },
            Op::Load(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalF32 { dst_f: RegF32 { id: a }, addr_rd: Reg64 { id: b } },
            },
            Op::Store(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32 { addr_rd: Reg64 { id: a }, val_f: RegF32 { id: b } },
            },
            Op::Widen(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalBf16ToF32 {
                    dst_f: RegF32 { id: a },
                    tmp_h: Reg16 { id: b },
                    addr_rd: Reg64 { id: c },
                },
            },
            Op::Narrow(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32AsBf16 {
                    addr_rd: Reg64 { id: a },
                    tmp_h: Reg16 { id: b },
                    val_f: RegF32 { id: c },
                },
            },
            Op::Choose(a, b, c, d) => FlatPtxLine::Inst {
                inst: KernelInst::SelpF32 {
                    dst_f: RegF32 { id: a },
                    a_f32: F32Operand::Bits { bits: b },
                    b_f: RegF32 { id: c },
                    pred: Pred { id: d },
                },
            },
            Op::Float(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::MovF32 {
                    dst_f: RegF32 { id: a },
                    src_f32: F32Operand::Bits { bits: b },
                },
            },
            Op::AddF(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::AddRnF32 {
                    dst_f: RegF32 { id: a },
                    lhs_f: RegF32 { id: b },
                    rhs_f32: F32Operand::Reg { reg: RegF32 { id: c } },
                },
            },
            Op::MulF(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: RegF32 { id: a },
                    lhs_f: RegF32 { id: b },
                    rhs_f32: F32Operand::Reg { reg: RegF32 { id: c } },
                },
            },
            Op::ScaleF(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: RegF32 { id: a },
                    lhs_f: RegF32 { id: b },
                    rhs_f32: F32Operand::Bits { bits: c },
                },
            },
            Op::Fma(a, b, c, d) => FlatPtxLine::Inst {
                inst: KernelInst::FmaRnF32 {
                    dst_f: RegF32 { id: a },
                    a_f: RegF32 { id: b },
                    b_f: RegF32 { id: c },
                    c_f: RegF32 { id: d },
                },
            },
            Op::Max(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::MaxF32 {
                    dst_f: RegF32 { id: a },
                    lhs_f: RegF32 { id: b },
                    rhs_f: RegF32 { id: c },
                },
            },
            Op::Log2Scale(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: RegF32 { id: a },
                    lhs_f: RegF32 { id: b },
                    rhs_f32: F32Operand::Rounded {
                        value: Constant::InvLog { n: 2 },
                        bits: 0x3fb8aa3b,
                    },
                },
            },
            Op::Exp2(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::Ex2ApproxF32 {
                    dst_f: RegF32 { id: a },
                    src_f: RegF32 { id: b },
                    ftz: true,
                },
            },
            Op::Rcp(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::RcpApproxFtzF32 {
                    dst_f: RegF32 { id: a },
                    src_f: RegF32 { id: b },
                },
            },
            Op::Rsqrt(a, b) => FlatPtxLine::Inst {
                inst: KernelInst::RsqrtApproxFtzF32 {
                    dst_f: RegF32 { id: a },
                    src_f: RegF32 { id: b },
                },
            },
            Op::Shuffle(a, b, c) => FlatPtxLine::Inst {
                inst: KernelInst::ShflSyncBflyF32 {
                    dst_f: RegF32 { id: a },
                    src_f: RegF32 { id: b },
                    offset: c,
                    clamp: 31,
                    membermask: 4294967295,
                },
            },
            Op::Label(a) => FlatPtxLine::Label { id: a },
            Op::Jump(a) => FlatPtxLine::Branch { target_label: a },
            Op::Test(a, b, c) => FlatPtxLine::BranchIf {
                pred: Pred { id: a },
                negated: b,
                target_label: c,
            },
            Op::Ret => FlatPtxLine::Ret,
        }
    }
}

pub open spec fn at(lines: Seq<FlatPtxLine>, pc: int, op: Op) -> bool {
    0 <= pc < lines.len() && lines[pc] == op.line()
}

} // verus!
