//! Operand comparison is directional. Unrecognized forms are declined.
use super::code::*;
use super::*;
mod arithmetic;
use arithmetic::matches_arithmetic;
use verikernel_model::launch::CmpOp;
verus! {

fn special(x: SpecialReg, y: SpecialReg) -> (ok: bool)
    ensures
        ok ==> x == y,
{
    use SpecialReg::*;
    matches!((x,y),(TidX,TidX)|(TidY,TidY)|(CtaIdX,CtaIdX)|(CtaIdY,CtaIdY)|(LaneId,LaneId))
}

fn comparison(x: CmpOp, y: CmpOp) -> (ok: bool)
    ensures
        ok ==> x == y,
{
    use CmpOp::*;
    matches!((x,y),(Lt,Lt)|(Eq,Eq)|(Ge,Ge)|(Ne,Ne))
}

pub fn check(lines: &[FlatPtxLine], pc: usize, op: Op) -> (ok: bool)
    ensures
        ok ==> at(lines@, pc as int, op),
{
    if pc >= lines.len() {
        return false;
    }
    match (op, &lines[pc]) {
        (
            Op::Ptr(a, b),
            FlatPtxLine::Inst {
                inst: KernelInst::LoadParamU64 { dst_rd: Reg64 { id: dst_rd }, param_id },
            },
        ) => *dst_rd == a && *param_id == b,
        (
            Op::Dim(a, b),
            FlatPtxLine::Inst {
                inst: KernelInst::LoadParamU32 { dst_r: Reg32 { id: dst_r }, param_id },
            },
        ) => *dst_r == a && *param_id == b,
        (
            Op::Coord(a, b),
            FlatPtxLine::Inst { inst: KernelInst::ReadSpecial { dst_r: Reg32 { id: dst_r }, reg } },
        ) => *dst_r == a && special(*reg, b),
        (
            Op::Mov(a, b),
            FlatPtxLine::Inst {
                inst: KernelInst::MovU32 {
                    dst_r: Reg32 { id: dst_r },
                    src_u32: U32Operand::Imm { val: src_u32 },
                },
            },
        ) => *dst_r == a && *src_u32 == b,
        (
            Op::AddImm(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: Reg32 { id: dst_r },
                    lhs_r: Reg32 { id: lhs_r },
                    rhs_u32: U32Operand::Imm { val: rhs_u32 },
                },
            },
        ) => *dst_r == a && *lhs_r == b && *rhs_u32 == c,
        (
            Op::Mad(a, b, c, d),
            FlatPtxLine::Inst {
                inst: KernelInst::MadLoU32 {
                    dst_r: Reg32 { id: dst_r },
                    a_r: Reg32 { id: a_r },
                    b_u32: U32Operand::Imm { val: b_u32 },
                    c_r: Reg32 { id: c_r },
                },
            },
        ) => *dst_r == a && *a_r == b && *b_u32 == c && *c_r == d,
        (
            Op::MadReg(a, b, c, d),
            FlatPtxLine::Inst {
                inst: KernelInst::MadLoU32 {
                    dst_r: Reg32 { id: dst_r },
                    a_r: Reg32 { id: a_r },
                    b_u32: U32Operand::Reg { reg: Reg32 { id: b_u32 } },
                    c_r: Reg32 { id: c_r },
                },
            },
        ) => *dst_r == a && *a_r == b && *b_u32 == c && *c_r == d,
        (
            Op::Shift(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::ShrU32 {
                    dst_r: Reg32 { id: dst_r },
                    src_r: Reg32 { id: src_r },
                    shift,
                },
            },
        ) => *dst_r == a && *src_r == b && *shift == c,
        (
            Op::Mask(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::AndB32 {
                    dst_r: Reg32 { id: dst_r },
                    src_r: Reg32 { id: src_r },
                    mask,
                },
            },
        ) => *dst_r == a && *src_r == b && *mask == c,
        (
            Op::Wide(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::MulWideU32 {
                    dst_rd: Reg64 { id: dst_rd },
                    lhs_r: Reg32 { id: lhs_r },
                    rhs_u32: U32Operand::Imm { val: rhs_u32 },
                },
            },
        ) => *dst_rd == a && *lhs_r == b && *rhs_u32 == c,
        (
            Op::Plus(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::AddU64 {
                    dst_rd: Reg64 { id: dst_rd },
                    lhs_rd: Reg64 { id: lhs_rd },
                    rhs_rd: Reg64 { id: rhs_rd },
                },
            },
        ) => *dst_rd == a && *lhs_rd == b && *rhs_rd == c,
        (
            Op::Compare(a, b, c, d),
            FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: Pred { id: dst_p },
                    op,
                    lhs_r: Reg32 { id: lhs_r },
                    rhs_u32: U32Operand::Reg { reg: Reg32 { id: rhs_u32 } },
                },
            },
        ) => *dst_p == a && comparison(*op, b) && *lhs_r == c && *rhs_u32 == d,
        (
            Op::Limit(a, b, c, d),
            FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: Pred { id: dst_p },
                    op,
                    lhs_r: Reg32 { id: lhs_r },
                    rhs_u32: U32Operand::Imm { val: rhs_u32 },
                },
            },
        ) => *dst_p == a && comparison(*op, b) && *lhs_r == c && *rhs_u32 == d,
        (
            Op::LoadIndex(a, b),
            FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalU32 {
                    dst_r: Reg32 { id: dst_r },
                    addr_rd: Reg64 { id: addr_rd },
                },
            },
        ) => *dst_r == a && *addr_rd == b,
        (
            Op::Load(a, b),
            FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalF32 {
                    dst_f: RegF32 { id: dst_f },
                    addr_rd: Reg64 { id: addr_rd },
                },
            },
        ) => *dst_f == a && *addr_rd == b,
        (
            Op::Store(a, b),
            FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32 {
                    addr_rd: Reg64 { id: addr_rd },
                    val_f: RegF32 { id: val_f },
                },
            },
        ) => *addr_rd == a && *val_f == b,
        (
            Op::Widen(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalBf16ToF32 {
                    dst_f: RegF32 { id: dst_f },
                    tmp_h: Reg16 { id: tmp_h },
                    addr_rd: Reg64 { id: addr_rd },
                },
            },
        ) => *dst_f == a && *tmp_h == b && *addr_rd == c,
        (
            Op::Narrow(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32AsBf16 {
                    addr_rd: Reg64 { id: addr_rd },
                    tmp_h: Reg16 { id: tmp_h },
                    val_f: RegF32 { id: val_f },
                },
            },
        ) => *addr_rd == a && *tmp_h == b && *val_f == c,
        (
            Op::Choose(a, b, c, d),
            FlatPtxLine::Inst {
                inst: KernelInst::SelpF32 {
                    dst_f: RegF32 { id: dst_f },
                    a_f32: F32Operand::Bits { bits: a_f32 },
                    b_f: RegF32 { id: b_f },
                    pred: Pred { id: pred },
                },
            },
        ) => *dst_f == a && *a_f32 == b && *b_f == c && *pred == d,
        (Op::Label(a), FlatPtxLine::Label { id }) => *id == a,
        (Op::Jump(a), FlatPtxLine::Branch { target_label }) => *target_label == a,
        (
            Op::Test(a, b, c),
            FlatPtxLine::BranchIf { pred: Pred { id: pred }, negated, target_label },
        ) => *pred == a && *negated == b && *target_label == c,
        (Op::Ret, FlatPtxLine::Ret) => true,
        _ => matches_arithmetic(&lines[pc], op),
    }
}

} // verus!
