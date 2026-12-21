//! Structural schedule matching on verified lowered PTX. The row test
//! must dominate the loads and, separately, the output write.
use super::grid::*;
use super::op::Op;
use super::plan::Plan;

verus! {

pub open spec fn entry(ls: Seq<FlatPtxLine>, q: u32, height: u32) -> bool {
    &&& Op::Param(0, q).at(ls, 0)
    &&& Op::Special(1, SpecialReg::CtaIdX).at(ls, 1)
    &&& Op::Special(2, SpecialReg::CtaIdY).at(ls, 2)
    &&& Op::Special(3, SpecialReg::CtaIdZ).at(ls, 3)
    &&& Op::Special(4, SpecialReg::TidX).at(ls, 4)
    &&& Op::Special(5, SpecialReg::TidY).at(ls, 5)
    &&& Op::Stride(6, 1, 32, 4).at(ls, 6)
    &&& Op::Stride(7, 2, height, 5).at(ls, 7)
    &&& Op::Lt(0, 7, 0).at(ls, 8)
}

pub(super) fn check_entry(ls: &[FlatPtxLine], q: u32, height: u32) -> (ok: bool)
    ensures
        ok ==> entry(ls@, q, height),
{
    Op::Param(0, q).matches(ls, 0) && Op::Special(1, SpecialReg::CtaIdX).matches(ls, 1)
        && Op::Special(2, SpecialReg::CtaIdY).matches(ls, 2) && Op::Special(
        3,
        SpecialReg::CtaIdZ,
    ).matches(ls, 3) && Op::Special(4, SpecialReg::TidX).matches(ls, 4) && Op::Special(
        5,
        SpecialReg::TidY,
    ).matches(ls, 5) && Op::Stride(6, 1, 32, 4).matches(ls, 6) && Op::Stride(
        7,
        2,
        height,
        5,
    ).matches(ls, 7) && Op::Lt(0, 7, 0).matches(ls, 8)
}

pub open spec fn dot(ls: Seq<FlatPtxLine>, p: Plan) -> bool {
    let stride = (2 * p.k) as u32;
    &&& Op::Pointer(0, 0).at(ls, 9)
    &&& Op::Pointer(1, 1).at(ls, 10)
    &&& Op::Pointer(2, 2).at(ls, 11)
    &&& Op::Stride(8, 7, p.splits, 3).at(ls, 12)
    &&& Op::Stride(9, 6, p.splits, 3).at(ls, 13)
    &&& Op::Mad(10, 3, 0, 7).at(ls, 14)
    &&& Op::Stride(10, 10, p.n, 6).at(ls, 15)
    &&& Op::Const(0, 0).at(ls, 16)
    &&& Op::Unless(0, 1).at(ls, 17)
    &&& Op::Wide(3, 8, stride).at(ls, 18)
    &&& Op::AddPtr(3, 0, 3).at(ls, 19)
    &&& Op::Wide(4, 9, stride).at(ls, 20)
    &&& Op::AddPtr(4, 1, 4).at(ls, 21)
    &&& Op::Imm(11, 0).at(ls, 22)
    &&& Op::Imm(12, p.end).at(ls, 23)
    &&& Op::Imm(13, p.k).at(ls, 24)
    &&& Op::Label(2).at(ls, 25)
    &&& Op::Lt(1, 11, 12).at(ls, 26)
    &&& Op::Unless(1, 3).at(ls, 27)
    &&& Op::Const(1, 0).at(ls, 28)
    &&& Op::Const(2, 0).at(ls, 29)
    &&& Op::Lt(2, 11, 13).at(ls, 30)
    &&& Op::Unless(2, 4).at(ls, 31)
    &&& Op::Wide(5, 11, 2).at(ls, 32)
    &&& Op::AddPtr(6, 3, 5).at(ls, 33)
    &&& Op::AddPtr(7, 4, 5).at(ls, 34)
    &&& Op::Bf16(1, 6).at(ls, 35)
    &&& Op::Bf16(2, 7).at(ls, 36)
    &&& Op::Label(4).at(ls, 37)
    &&& Op::Fma(0, 1, 2, 0).at(ls, 38)
    &&& Op::Inc(11, 11, 1).at(ls, 39)
    &&& Op::Goto(2).at(ls, 40)
    &&& Op::Label(3).at(ls, 41)
    &&& Op::Label(1).at(ls, 42)
    &&& Op::Unless(0, 5).at(ls, 43)
    &&& Op::Wide(8, 10, 4).at(ls, 44)
    &&& Op::AddPtr(8, 2, 8).at(ls, 45)
    &&& Op::Write(8, 0).at(ls, 46)
    &&& Op::Label(5).at(ls, 47)
    &&& Op::Return.at(ls, 48)
}

pub(super) fn check_dot(ls: &[FlatPtxLine], p: Plan) -> (ok: bool)
    requires
        p.k <= 155648,
    ensures
        ok ==> dot(ls@, p),
{
    let stride = 2 * p.k;
    Op::Pointer(0, 0).matches(ls, 9) && Op::Pointer(1, 1).matches(ls, 10) && Op::Pointer(
        2,
        2,
    ).matches(ls, 11) && Op::Stride(8, 7, p.splits, 3).matches(ls, 12) && Op::Stride(
        9,
        6,
        p.splits,
        3,
    ).matches(ls, 13) && Op::Mad(10, 3, 0, 7).matches(ls, 14) && Op::Stride(10, 10, p.n, 6).matches(
        ls,
        15,
    ) && Op::Const(0, 0).matches(ls, 16) && Op::Unless(0, 1).matches(ls, 17) && Op::Wide(
        3,
        8,
        stride,
    ).matches(ls, 18) && Op::AddPtr(3, 0, 3).matches(ls, 19) && Op::Wide(4, 9, stride).matches(
        ls,
        20,
    ) && Op::AddPtr(4, 1, 4).matches(ls, 21) && Op::Imm(11, 0).matches(ls, 22) && Op::Imm(
        12,
        p.end,
    ).matches(ls, 23) && Op::Imm(13, p.k).matches(ls, 24) && Op::Label(2).matches(ls, 25) && Op::Lt(
        1,
        11,
        12,
    ).matches(ls, 26) && Op::Unless(1, 3).matches(ls, 27) && Op::Const(1, 0).matches(ls, 28)
        && Op::Const(2, 0).matches(ls, 29) && Op::Lt(2, 11, 13).matches(ls, 30) && Op::Unless(
        2,
        4,
    ).matches(ls, 31) && Op::Wide(5, 11, 2).matches(ls, 32) && Op::AddPtr(6, 3, 5).matches(ls, 33)
        && Op::AddPtr(7, 4, 5).matches(ls, 34) && Op::Bf16(1, 6).matches(ls, 35) && Op::Bf16(
        2,
        7,
    ).matches(ls, 36) && Op::Label(4).matches(ls, 37) && Op::Fma(0, 1, 2, 0).matches(ls, 38)
        && Op::Inc(11, 11, 1).matches(ls, 39) && Op::Goto(2).matches(ls, 40) && Op::Label(
        3,
    ).matches(ls, 41) && Op::Label(1).matches(ls, 42) && Op::Unless(0, 5).matches(ls, 43)
        && Op::Wide(8, 10, 4).matches(ls, 44) && Op::AddPtr(8, 2, 8).matches(ls, 45) && Op::Write(
        8,
        0,
    ).matches(ls, 46) && Op::Label(5).matches(ls, 47) && Op::Return.matches(ls, 48)
}

pub open spec fn join(ls: Seq<FlatPtxLine>, p: Plan) -> bool {
    &&& Op::Unless(0, 1).at(ls, 9)
    &&& Op::Pointer(0, 0).at(ls, 10)
    &&& Op::Pointer(1, 1).at(ls, 11)
    &&& Op::Stride(8, 7, p.n, 6).at(ls, 12)
    &&& Op::Stride(9, 0, p.n, 8).at(ls, 13)
    &&& Op::Wide(2, 8, 4).at(ls, 14)
    &&& Op::AddPtr(2, 0, 2).at(ls, 15)
    &&& Op::Wide(3, 9, 4).at(ls, 16)
    &&& Op::AddPtr(3, 0, 3).at(ls, 17)
    &&& Op::Wide(4, 8, 4).at(ls, 18)
    &&& Op::AddPtr(4, 1, 4).at(ls, 19)
    &&& Op::Read(0, 2).at(ls, 20)
    &&& Op::Read(1, 3).at(ls, 21)
    &&& Op::Plus(0, 0, 1).at(ls, 22)
    &&& Op::Write(4, 0).at(ls, 23)
    &&& Op::Label(1).at(ls, 24)
    &&& Op::Return.at(ls, 25)
}

pub(super) fn check_join(ls: &[FlatPtxLine], p: Plan) -> (ok: bool)
    ensures
        ok ==> join(ls@, p),
{
    Op::Unless(0, 1).matches(ls, 9) && Op::Pointer(0, 0).matches(ls, 10) && Op::Pointer(
        1,
        1,
    ).matches(ls, 11) && Op::Stride(8, 7, p.n, 6).matches(ls, 12) && Op::Stride(
        9,
        0,
        p.n,
        8,
    ).matches(ls, 13) && Op::Wide(2, 8, 4).matches(ls, 14) && Op::AddPtr(2, 0, 2).matches(ls, 15)
        && Op::Wide(3, 9, 4).matches(ls, 16) && Op::AddPtr(3, 0, 3).matches(ls, 17) && Op::Wide(
        4,
        8,
        4,
    ).matches(ls, 18) && Op::AddPtr(4, 1, 4).matches(ls, 19) && Op::Read(0, 2).matches(ls, 20)
        && Op::Read(1, 3).matches(ls, 21) && Op::Plus(0, 0, 1).matches(ls, 22) && Op::Write(
        4,
        0,
    ).matches(ls, 23) && Op::Label(1).matches(ls, 24) && Op::Return.matches(ls, 25)
}

} // verus!
