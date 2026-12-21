//! Match floating instructions and their exact choice of immediates.
use super::*;

verus! {

pub fn matches_arithmetic(line: &FlatPtxLine, op: Op) -> (ok: bool)
    ensures
        ok ==> *line == op.line(),
{
    match (op, line) {
        (
            Op::Float(a, b),
            FlatPtxLine::Inst {
                inst: KernelInst::MovF32 {
                    dst_f: RegF32 { id: dst_f },
                    src_f32: F32Operand::Bits { bits: src_f32 },
                },
            },
        ) => *dst_f == a && *src_f32 == b,
        (
            Op::AddF(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::AddRnF32 {
                    dst_f: RegF32 { id: dst_f },
                    lhs_f: RegF32 { id: lhs_f },
                    rhs_f32: F32Operand::Reg { reg: RegF32 { id: rhs_f32 } },
                },
            },
        ) => *dst_f == a && *lhs_f == b && *rhs_f32 == c,
        (
            Op::MulF(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: RegF32 { id: dst_f },
                    lhs_f: RegF32 { id: lhs_f },
                    rhs_f32: F32Operand::Reg { reg: RegF32 { id: rhs_f32 } },
                },
            },
        ) => *dst_f == a && *lhs_f == b && *rhs_f32 == c,
        (
            Op::ScaleF(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: RegF32 { id: dst_f },
                    lhs_f: RegF32 { id: lhs_f },
                    rhs_f32: F32Operand::Bits { bits: rhs_f32 },
                },
            },
        ) => *dst_f == a && *lhs_f == b && *rhs_f32 == c,
        (
            Op::Fma(a, b, c, d),
            FlatPtxLine::Inst {
                inst: KernelInst::FmaRnF32 {
                    dst_f: RegF32 { id: dst_f },
                    a_f: RegF32 { id: a_f },
                    b_f: RegF32 { id: b_f },
                    c_f: RegF32 { id: c_f },
                },
            },
        ) => *dst_f == a && *a_f == b && *b_f == c && *c_f == d,
        (
            Op::Max(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::MaxF32 {
                    dst_f: RegF32 { id: dst_f },
                    lhs_f: RegF32 { id: lhs_f },
                    rhs_f: RegF32 { id: rhs_f },
                },
            },
        ) => *dst_f == a && *lhs_f == b && *rhs_f == c,
        (
            Op::Log2Scale(a, b),
            FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f,
                    lhs_f,
                    rhs_f32: F32Operand::Rounded {
                        value: Constant::InvLog { n: 2 },
                        bits: 0x3fb8aa3b,
                    },
                },
            },
        ) => dst_f.id == a && lhs_f.id == b,
        (
            Op::Exp2(a, b),
            FlatPtxLine::Inst { inst: KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true } },
        ) => dst_f.id == a && src_f.id == b,
        (
            Op::Rcp(a, b),
            FlatPtxLine::Inst { inst: KernelInst::RcpApproxFtzF32 { dst_f, src_f } },
        ) => dst_f.id == a && src_f.id == b,
        (
            Op::Rsqrt(a, b),
            FlatPtxLine::Inst {
                inst: KernelInst::RsqrtApproxFtzF32 {
                    dst_f: RegF32 { id: dst_f },
                    src_f: RegF32 { id: src_f },
                },
            },
        ) => *dst_f == a && *src_f == b,
        (
            Op::Shuffle(a, b, c),
            FlatPtxLine::Inst {
                inst: KernelInst::ShflSyncBflyF32 {
                    dst_f: RegF32 { id: dst_f },
                    src_f: RegF32 { id: src_f },
                    offset,
                    clamp: 31,
                    membermask: 4294967295,
                },
            },
        ) => *dst_f == a && *src_f == b && *offset == c,
        _ => false,
    }
}

} // verus!
