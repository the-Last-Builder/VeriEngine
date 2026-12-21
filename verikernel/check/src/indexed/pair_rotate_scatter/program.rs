//! Instruction sequence, register budgets and control-flow targets.
use super::super::code::{Op::*, *};
use super::super::compare::check;
use super::*;
use verikernel_model::ir::SpecialReg::*;
use verikernel_model::launch::CmpOp::*;

verus! {

pub open spec fn program(p: &KernelProgram, l: Seq<FlatPtxLine>) -> bool {
    &&& p.reg_p_count >= 4
    &&& p.reg_r_count >= 13
    &&& p.reg_rd_count >= 14
    &&& p.reg_f_count >= 6
    &&& l.len() == 73
    &&& address::prefix(l, 7)
    &&& at(l, 7, Dim(0, 7))
    &&& at(l, 8, Coord(1, CtaIdX))
    &&& at(l, 9, AddImm(1, 1, 16))
    &&& at(l, 10, Coord(2, CtaIdY))
    &&& at(l, 11, Coord(3, TidX))
    &&& at(l, 12, Coord(4, TidY))
    &&& at(l, 13, Mad(2, 2, 2, 4))
    &&& at(l, 14, Compare(0, Lt, 2, 0))
    &&& at(l, 15, Test(0, true, 1))
    &&& at(l, 16, LoadIndex(4, 3))
    &&& at(l, 17, LoadIndex(5, 4))
    &&& at(l, 18, Shift(6, 4, 4))
    &&& at(l, 19, Mad(6, 5, 8, 6))
    &&& at(l, 20, Wide(7, 6, 4))
    &&& at(l, 21, Plus(7, 5, 7))
    &&& at(l, 22, LoadIndex(6, 7))
    &&& at(l, 23, Mask(7, 4, 15))
    &&& at(l, 24, Mad(6, 6, 16, 7))
    &&& at(l, 25, Compare(1, Eq, 1, 6))
    &&& at(l, 26, Test(1, true, 2))
    &&& at(l, 27, MadReg(8, 6, 0, 2))
    &&& at(l, 28, Mad(8, 8, 256, 3))
    &&& at(l, 29, Wide(8, 8, 4))
    &&& at(l, 30, Plus(8, 6, 8))
    &&& at(l, 31, Mad(9, 2, 256, 3))
    &&& at(l, 32, Wide(9, 9, 4))
    &&& at(l, 33, Plus(9, 0, 9))
    &&& at(l, 34, Load(0, 9))
    &&& at(l, 35, Limit(2, Lt, 3, 128))
    &&& at(l, 36, Test(2, true, 4))
    &&& at(l, 37, AddImm(10, 3, 64))
    &&& at(l, 38, Mask(10, 10, 127))
    &&& at(l, 39, Mad(10, 2, 256, 10))
    &&& at(l, 40, Wide(10, 10, 4))
    &&& at(l, 41, Plus(10, 0, 10))
    &&& at(l, 42, Load(1, 10))
    &&& at(l, 43, Mask(11, 3, 63))
    &&& at(l, 44, Mad(11, 4, 64, 11))
    &&& at(l, 45, Wide(11, 11, 4))
    &&& at(l, 46, Plus(11, 1, 11))
    &&& at(l, 47, Wide(12, 11, 4))
    &&& at(l, 48, Plus(12, 2, 12))
    &&& at(l, 49, Load(2, 11))
    &&& at(l, 50, Load(3, 12))
    &&& at(l, 51, Limit(3, Lt, 3, 64))
    &&& at(l, 52, Float(4, 1065353216))
    &&& at(l, 53, Choose(4, 3212836864, 4, 3))
    &&& at(l, 54, MulF(3, 4, 3))
    &&& at(l, 55, MulF(2, 0, 2))
    &&& at(l, 56, Fma(2, 1, 3, 2))
    &&& at(l, 57, Store(8, 2))
    &&& at(l, 58, Jump(5))
    &&& at(l, 59, Label(4))
    &&& at(l, 60, Store(8, 0))
    &&& at(l, 61, Label(5))
    &&& at(l, 62, Jump(3))
    &&& at(l, 63, Label(2))
    &&& at(l, 64, MadReg(12, 1, 0, 2))
    &&& at(l, 65, Mad(12, 12, 256, 3))
    &&& at(l, 66, Wide(13, 12, 4))
    &&& at(l, 67, Plus(13, 6, 13))
    &&& at(l, 68, Load(5, 13))
    &&& at(l, 69, Store(13, 5))
    &&& at(l, 70, Label(3))
    &&& at(l, 71, Label(1))
    &&& at(l, 72, Ret)
}

pub fn check_program(p: &KernelProgram, l: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> program(p, l@),
{
    p.reg_p_count >= 4 && p.reg_r_count >= 13 && p.reg_rd_count >= 14 && p.reg_f_count >= 6
        && l.len() == 73 && address::check(l, 7) && check(l, 7, Dim(0, 7)) && check(
        l,
        8,
        Coord(1, CtaIdX),
    ) && check(l, 9, AddImm(1, 1, 16)) && check(l, 10, Coord(2, CtaIdY)) && check(
        l,
        11,
        Coord(3, TidX),
    ) && check(l, 12, Coord(4, TidY)) && check(l, 13, Mad(2, 2, 2, 4)) && check(
        l,
        14,
        Compare(0, Lt, 2, 0),
    ) && check(l, 15, Test(0, true, 1)) && check(l, 16, LoadIndex(4, 3)) && check(
        l,
        17,
        LoadIndex(5, 4),
    ) && check(l, 18, Shift(6, 4, 4)) && check(l, 19, Mad(6, 5, 8, 6)) && check(
        l,
        20,
        Wide(7, 6, 4),
    ) && check(l, 21, Plus(7, 5, 7)) && check(l, 22, LoadIndex(6, 7)) && check(
        l,
        23,
        Mask(7, 4, 15),
    ) && check(l, 24, Mad(6, 6, 16, 7)) && check(l, 25, Compare(1, Eq, 1, 6)) && check(
        l,
        26,
        Test(1, true, 2),
    ) && check(l, 27, MadReg(8, 6, 0, 2)) && check(l, 28, Mad(8, 8, 256, 3)) && check(
        l,
        29,
        Wide(8, 8, 4),
    ) && check(l, 30, Plus(8, 6, 8)) && check(l, 31, Mad(9, 2, 256, 3)) && check(
        l,
        32,
        Wide(9, 9, 4),
    ) && check(l, 33, Plus(9, 0, 9)) && check(l, 34, Load(0, 9)) && check(
        l,
        35,
        Limit(2, Lt, 3, 128),
    ) && check(l, 36, Test(2, true, 4)) && check(l, 37, AddImm(10, 3, 64)) && check(
        l,
        38,
        Mask(10, 10, 127),
    ) && check(l, 39, Mad(10, 2, 256, 10)) && check(l, 40, Wide(10, 10, 4)) && check(
        l,
        41,
        Plus(10, 0, 10),
    ) && check(l, 42, Load(1, 10)) && check(l, 43, Mask(11, 3, 63)) && check(
        l,
        44,
        Mad(11, 4, 64, 11),
    ) && check(l, 45, Wide(11, 11, 4)) && check(l, 46, Plus(11, 1, 11)) && check(
        l,
        47,
        Wide(12, 11, 4),
    ) && check(l, 48, Plus(12, 2, 12)) && check(l, 49, Load(2, 11)) && check(l, 50, Load(3, 12))
        && check(l, 51, Limit(3, Lt, 3, 64)) && check(l, 52, Float(4, 1065353216)) && check(
        l,
        53,
        Choose(4, 3212836864, 4, 3),
    ) && check(l, 54, MulF(3, 4, 3)) && check(l, 55, MulF(2, 0, 2)) && check(l, 56, Fma(2, 1, 3, 2))
        && check(l, 57, Store(8, 2)) && check(l, 58, Jump(5)) && check(l, 59, Label(4)) && check(
        l,
        60,
        Store(8, 0),
    ) && check(l, 61, Label(5)) && check(l, 62, Jump(3)) && check(l, 63, Label(2)) && check(
        l,
        64,
        MadReg(12, 1, 0, 2),
    ) && check(l, 65, Mad(12, 12, 256, 3)) && check(l, 66, Wide(13, 12, 4)) && check(
        l,
        67,
        Plus(13, 6, 13),
    ) && check(l, 68, Load(5, 13)) && check(l, 69, Store(13, 5)) && check(l, 70, Label(3)) && check(
        l,
        71,
        Label(1),
    ) && check(l, 72, Ret)
}

} // verus!
