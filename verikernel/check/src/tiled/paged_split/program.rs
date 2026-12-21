//! Address, guard, reduction and store sequences surrounding the dot products.
use crate::tiled::tail_gemm::{grid::*, op::*};
verus! {

pub open spec fn start(ls: Seq<FlatPtxLine>, count: u32) -> bool {
    &&& Op::Param(0, count).at(ls, 0)
    &&& Op::Special(1, SpecialReg::CtaIdX).at(ls, 1)
    &&& Op::Special(2, SpecialReg::CtaIdY).at(ls, 2)
    &&& Op::Special(3, SpecialReg::CtaIdZ).at(ls, 3)
    &&& Op::Special(4, SpecialReg::TidX).at(ls, 4)
}

pub(super) fn check_start(ls: &[FlatPtxLine], count: u32) -> (ok: bool)
    ensures
        ok ==> start(ls@, count),
{
    Op::Param(0, count).matches(ls, 0) && Op::Special(1, SpecialReg::CtaIdX).matches(ls, 1)
        && Op::Special(2, SpecialReg::CtaIdY).matches(ls, 2) && Op::Special(
        3,
        SpecialReg::CtaIdZ,
    ).matches(ls, 3) && Op::Special(4, SpecialReg::TidX).matches(ls, 4)
}

#[verifier::opaque]
pub open spec fn pointers(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Pointer(0, 0).at(ls, 5)
    &&& Op::Pointer(1, 1).at(ls, 6)
    &&& Op::Pointer(2, 2).at(ls, 7)
    &&& Op::Pointer(3, 3).at(ls, 8)
    &&& Op::Pointer(4, 4).at(ls, 9)
    &&& Op::Pointer(5, 5).at(ls, 10)
}

#[verifier::opaque]
pub open spec fn length_load(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Mask(5, 3, 1).at(ls, 11)
    &&& Op::Shift(6, 3, 1).at(ls, 12)
    &&& Op::Shift(7, 2, 1).at(ls, 13)
    &&& Op::Wide(6, 5, 4).at(ls, 14)
    &&& Op::AddPtr(6, 4, 6).at(ls, 15)
    &&& Op::ReadInt(8, 6).at(ls, 16)
}

#[verifier::opaque]
pub open spec fn limits(ls: Seq<FlatPtxLine>, width: u32) -> bool {
    &&& Op::Sub(8, 8, 0).at(ls, 17)
    &&& Op::Add(8, 8, 1).at(ls, 18)
    &&& Op::Inc(8, 8, 1).at(ls, 19)
    &&& Op::Imm(9, 0).at(ls, 20)
    &&& Op::Stride(10, 6, 2048, 9).at(ls, 21)
    &&& Op::Inc(11, 10, width).at(ls, 22)
    &&& Op::Min(8, 8, 11).at(ls, 23)
}

#[verifier::opaque]
pub open spec fn rows(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Stride(12, 5, 4, 2).at(ls, 24)
    &&& Op::Mad(12, 12, 0, 1).at(ls, 25)
    &&& Op::Stride(13, 3, 4, 2).at(ls, 26)
    &&& Op::Mad(13, 13, 0, 1).at(ls, 27)
    &&& Op::Stride(14, 13, 128, 4).at(ls, 28)
    &&& Op::Wide(7, 12, 256).at(ls, 29)
    &&& Op::AddPtr(7, 0, 7).at(ls, 30)
}

#[verifier::opaque]
pub open spec fn constants(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Imm(15, 128).at(ls, 31)
    &&& Op::Imm(16, 512).at(ls, 32)
    &&& Op::Const(0, 0xc1800000).at(ls, 33)
    &&& Op::Inc(17, 10, 0).at(ls, 34)
}

pub open spec fn common(ls: Seq<FlatPtxLine>, width: u32) -> bool {
    &&& pointers(ls)
    &&& length_load(ls)
    &&& limits(ls, width)
    &&& rows(ls)
    &&& constants(ls)
}

pub(super) fn check_common(ls: &[FlatPtxLine], width: u32) -> (ok: bool)
    ensures
        ok ==> common(ls@, width),
{
    proof {
        reveal(pointers);
        reveal(length_load);
        reveal(limits);
        reveal(rows);
        reveal(constants);
    }
    Op::Pointer(0, 0).matches(ls, 5) && Op::Pointer(1, 1).matches(ls, 6) && Op::Pointer(
        2,
        2,
    ).matches(ls, 7) && Op::Pointer(3, 3).matches(ls, 8) && Op::Pointer(4, 4).matches(ls, 9)
        && Op::Pointer(5, 5).matches(ls, 10) && Op::Mask(5, 3, 1).matches(ls, 11) && Op::Shift(
        6,
        3,
        1,
    ).matches(ls, 12) && Op::Shift(7, 2, 1).matches(ls, 13) && Op::Wide(6, 5, 4).matches(ls, 14)
        && Op::AddPtr(6, 4, 6).matches(ls, 15) && Op::ReadInt(8, 6).matches(ls, 16) && Op::Sub(
        8,
        8,
        0,
    ).matches(ls, 17) && Op::Add(8, 8, 1).matches(ls, 18) && Op::Inc(8, 8, 1).matches(ls, 19)
        && Op::Imm(9, 0).matches(ls, 20) && Op::Stride(10, 6, 2048, 9).matches(ls, 21) && Op::Inc(
        11,
        10,
        width,
    ).matches(ls, 22) && Op::Min(8, 8, 11).matches(ls, 23) && Op::Stride(12, 5, 4, 2).matches(
        ls,
        24,
    ) && Op::Mad(12, 12, 0, 1).matches(ls, 25) && Op::Stride(13, 3, 4, 2).matches(ls, 26)
        && Op::Mad(13, 13, 0, 1).matches(ls, 27) && Op::Stride(14, 13, 128, 4).matches(ls, 28)
        && Op::Wide(7, 12, 256).matches(ls, 29) && Op::AddPtr(7, 0, 7).matches(ls, 30) && Op::Imm(
        15,
        128,
    ).matches(ls, 31) && Op::Imm(16, 512).matches(ls, 32) && Op::Const(0, 0xc1800000).matches(
        ls,
        33,
    ) && Op::Inc(17, 10, 0).matches(ls, 34)
}

#[verifier::opaque]
pub open spec fn revisit(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Label(3).at(ls, 66)
    &&& Op::Max(0, 0, 1).at(ls, 67)
    &&& Op::Inc(17, 17, 1).at(ls, 68)
    &&& Op::Goto(1).at(ls, 69)
    &&& Op::Label(2).at(ls, 70)
    &&& Op::Const(5, 0).at(ls, 71)
    &&& Op::Const(6, 0).at(ls, 72)
    &&& Op::Inc(17, 10, 0).at(ls, 73)
}

pub(super) fn check_revisit(ls: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> revisit(ls@),
{
    proof {
        reveal(revisit);
    }
    Op::Label(3).matches(ls, 66) && Op::Max(0, 0, 1).matches(ls, 67) && Op::Inc(17, 17, 1).matches(
        ls,
        68,
    ) && Op::Goto(1).matches(ls, 69) && Op::Label(2).matches(ls, 70) && Op::Const(5, 0).matches(
        ls,
        71,
    ) && Op::Const(6, 0).matches(ls, 72) && Op::Inc(17, 10, 0).matches(ls, 73)
}

#[verifier::opaque]
pub open spec fn weighted(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Stride(20, 20, 128, 4).at(ls, 105)
    &&& Op::Wide(18, 20, 2).at(ls, 106)
    &&& Op::AddPtr(18, 2, 18).at(ls, 107)
    &&& Op::Bf16(8, 18).at(ls, 108)
    &&& Op::Label(8).at(ls, 109)
    &&& Op::Diff(11, 7, 0).at(ls, 110)
    &&& Op::Log2E(11, 11).at(ls, 111)
    &&& Op::Exp2(11, 11).at(ls, 112)
    &&& Op::Fma(5, 11, 8, 5).at(ls, 113)
    &&& Op::Plus(6, 6, 11).at(ls, 114)
    &&& Op::Inc(17, 17, 1).at(ls, 115)
    &&& Op::Goto(6).at(ls, 116)
    &&& Op::Label(7).at(ls, 117)
}

pub(super) fn check_weighted(ls: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> weighted(ls@),
{
    proof {
        reveal(weighted);
    }
    Op::Stride(20, 20, 128, 4).matches(ls, 105) && Op::Wide(18, 20, 2).matches(ls, 106)
        && Op::AddPtr(18, 2, 18).matches(ls, 107) && Op::Bf16(8, 18).matches(ls, 108) && Op::Label(
        8,
    ).matches(ls, 109) && Op::Diff(11, 7, 0).matches(ls, 110) && Op::Log2E(11, 11).matches(ls, 111)
        && Op::Exp2(11, 11).matches(ls, 112) && Op::Fma(5, 11, 8, 5).matches(ls, 113) && Op::Plus(
        6,
        6,
        11,
    ).matches(ls, 114) && Op::Inc(17, 17, 1).matches(ls, 115) && Op::Goto(6).matches(ls, 116)
        && Op::Label(7).matches(ls, 117)
}

#[verifier::opaque]
pub open spec fn quotient(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Rcp(6, 6).at(ls, 118)
    &&& Op::Product(5, 5, 6).at(ls, 119)
    &&& Op::Wide(19, 14, 4).at(ls, 120)
    &&& Op::AddPtr(19, 5, 19).at(ls, 121)
    &&& Op::Write(19, 5).at(ls, 122)
    &&& Op::Return.at(ls, 123)
}

pub(super) fn check_quotient(ls: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> quotient(ls@),
{
    proof {
        reveal(quotient);
    }
    Op::Rcp(6, 6).matches(ls, 118) && Op::Product(5, 5, 6).matches(ls, 119) && Op::Wide(
        19,
        14,
        4,
    ).matches(ls, 120) && Op::AddPtr(19, 5, 19).matches(ls, 121) && Op::Write(19, 5).matches(
        ls,
        122,
    ) && Op::Return.matches(ls, 123)
}

#[verifier::opaque]
pub open spec fn split_stores(ls: Seq<FlatPtxLine>) -> bool {
    &&& Op::Wide(19, 14, 4).at(ls, 118)
    &&& Op::AddPtr(19, 5, 19).at(ls, 119)
    &&& Op::Write(19, 5).at(ls, 120)
    &&& Op::Below(6, 4, 1).at(ls, 121)
    &&& Op::Unless(6, 11).at(ls, 122)
    &&& Op::Pointer(20, 6).at(ls, 123)
    &&& Op::Pointer(21, 7).at(ls, 124)
    &&& Op::Wide(22, 13, 4).at(ls, 125)
    &&& Op::AddPtr(22, 20, 22).at(ls, 126)
    &&& Op::Wide(23, 13, 4).at(ls, 127)
    &&& Op::AddPtr(23, 21, 23).at(ls, 128)
    &&& Op::Write(22, 0).at(ls, 129)
    &&& Op::Write(23, 6).at(ls, 130)
    &&& Op::Label(11).at(ls, 131)
    &&& Op::Return.at(ls, 132)
}

pub(super) fn check_split_stores(ls: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> split_stores(ls@),
{
    proof {
        reveal(split_stores);
    }
    Op::Wide(19, 14, 4).matches(ls, 118) && Op::AddPtr(19, 5, 19).matches(ls, 119) && Op::Write(
        19,
        5,
    ).matches(ls, 120) && Op::Below(6, 4, 1).matches(ls, 121) && Op::Unless(6, 11).matches(ls, 122)
        && Op::Pointer(20, 6).matches(ls, 123) && Op::Pointer(21, 7).matches(ls, 124) && Op::Wide(
        22,
        13,
        4,
    ).matches(ls, 125) && Op::AddPtr(22, 20, 22).matches(ls, 126) && Op::Wide(23, 13, 4).matches(
        ls,
        127,
    ) && Op::AddPtr(23, 21, 23).matches(ls, 128) && Op::Write(22, 0).matches(ls, 129) && Op::Write(
        23,
        6,
    ).matches(ls, 130) && Op::Label(11).matches(ls, 131) && Op::Return.matches(ls, 132)
}

} // verus!
