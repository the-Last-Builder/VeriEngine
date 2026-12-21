//! Instruction sequence, register budgets and control-flow targets.
use super::super::super::code::{Op::*, *};
use super::super::super::compare::check;
use super::*;
use verikernel_model::ir::SpecialReg::*;
use verikernel_model::launch::CmpOp::*;

verus! {

pub open spec fn plain(c: Config, p: &KernelProgram, l: Seq<FlatPtxLine>) -> bool {
    let w = c.width;
    let scale = c.bits();
    &&& p.reg_p_count >= 2
    &&& p.reg_h_count >= 1
    &&& p.reg_r_count >= 5
    &&& p.reg_rd_count >= 7
    &&& p.reg_f_count >= 7
    &&& l.len() == 57
    &&& address::prefix(l, 3)
    &&& at(l, 3, Coord(0, CtaIdY))
    &&& at(l, 4, Coord(1, TidX))
    &&& at(l, 5, Mov(2, w))
    &&& at(l, 6, Float(0, 0))
    &&& at(l, 7, Label(1))
    &&& at(l, 8, Compare(0, Lt, 1, 2))
    &&& at(l, 9, Test(0, true, 2))
    &&& at(l, 10, Mad(3, 0, w, 1))
    &&& at(l, 11, Wide(3, 3, 2))
    &&& at(l, 12, Plus(3, 0, 3))
    &&& at(l, 13, Widen(1, 0, 3))
    &&& at(l, 14, Fma(0, 1, 1, 0))
    &&& at(l, 15, AddImm(1, 1, 32))
    &&& at(l, 16, Jump(1))
    &&& at(l, 17, Label(2))
    &&& at(l, 18, Shuffle(2, 0, 1))
    &&& at(l, 19, AddF(0, 0, 2))
    &&& at(l, 20, Shuffle(2, 0, 2))
    &&& at(l, 21, AddF(0, 0, 2))
    &&& at(l, 22, Shuffle(2, 0, 4))
    &&& at(l, 23, AddF(0, 0, 2))
    &&& at(l, 24, Shuffle(2, 0, 8))
    &&& at(l, 25, AddF(0, 0, 2))
    &&& at(l, 26, Shuffle(2, 0, 16))
    &&& at(l, 27, AddF(0, 0, 2))
    &&& at(l, 28, ScaleF(0, 0, scale))
    &&& at(l, 29, Float(2, 0x37800000))
    &&& at(l, 30, AddF(0, 0, 2))
    &&& at(l, 31, Rsqrt(2, 0))
    &&& at(l, 32, Float(3, 0x3f000000))
    &&& at(l, 33, ScaleF(4, 2, 0xbf000000))
    &&& at(l, 34, MulF(0, 0, 2))
    &&& at(l, 35, Fma(3, 4, 0, 3))
    &&& at(l, 36, Fma(2, 2, 3, 2))
    &&& at(l, 37, Coord(1, TidX))
    &&& at(l, 38, Label(3))
    &&& at(l, 39, Compare(1, Lt, 1, 2))
    &&& at(l, 40, Test(1, true, 4))
    &&& at(l, 41, Mad(4, 0, w, 1))
    &&& at(l, 42, Wide(4, 4, 2))
    &&& at(l, 43, Plus(4, 0, 4))
    &&& at(l, 44, Widen(5, 0, 4))
    &&& at(l, 45, Wide(5, 1, 2))
    &&& at(l, 46, Plus(5, 1, 5))
    &&& at(l, 47, Widen(6, 0, 5))
    &&& at(l, 48, MulF(5, 5, 2))
    &&& at(l, 49, MulF(5, 5, 6))
    &&& at(l, 50, Wide(6, 4, 2))
    &&& at(l, 51, Plus(6, 2, 6))
    &&& at(l, 52, Narrow(6, 0, 5))
    &&& at(l, 53, AddImm(1, 1, 32))
    &&& at(l, 54, Jump(3))
    &&& at(l, 55, Label(4))
    &&& at(l, 56, Ret)
}

pub fn check_plain(c: Config, p: &KernelProgram, l: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> plain(c, p, l@),
{
    let w = c.width;
    let scale = if w == 128 {
        0x3c000000u32
    } else {
        0x39800000u32
    };
    p.reg_p_count >= 2 && p.reg_h_count >= 1 && p.reg_r_count >= 5 && p.reg_rd_count >= 7
        && p.reg_f_count >= 7 && l.len() == 57 && address::check(l, 3) && check(
        l,
        3,
        Coord(0, CtaIdY),
    ) && check(l, 4, Coord(1, TidX)) && check(l, 5, Mov(2, w)) && check(l, 6, Float(0, 0)) && check(
        l,
        7,
        Label(1),
    ) && check(l, 8, Compare(0, Lt, 1, 2)) && check(l, 9, Test(0, true, 2)) && check(
        l,
        10,
        Mad(3, 0, w, 1),
    ) && check(l, 11, Wide(3, 3, 2)) && check(l, 12, Plus(3, 0, 3)) && check(l, 13, Widen(1, 0, 3))
        && check(l, 14, Fma(0, 1, 1, 0)) && check(l, 15, AddImm(1, 1, 32)) && check(l, 16, Jump(1))
        && check(l, 17, Label(2)) && check(l, 18, Shuffle(2, 0, 1)) && check(l, 19, AddF(0, 0, 2))
        && check(l, 20, Shuffle(2, 0, 2)) && check(l, 21, AddF(0, 0, 2)) && check(
        l,
        22,
        Shuffle(2, 0, 4),
    ) && check(l, 23, AddF(0, 0, 2)) && check(l, 24, Shuffle(2, 0, 8)) && check(
        l,
        25,
        AddF(0, 0, 2),
    ) && check(l, 26, Shuffle(2, 0, 16)) && check(l, 27, AddF(0, 0, 2)) && check(
        l,
        28,
        ScaleF(0, 0, scale),
    ) && check(l, 29, Float(2, 0x37800000)) && check(l, 30, AddF(0, 0, 2)) && check(
        l,
        31,
        Rsqrt(2, 0),
    ) && check(l, 32, Float(3, 0x3f000000)) && check(l, 33, ScaleF(4, 2, 0xbf000000)) && check(
        l,
        34,
        MulF(0, 0, 2),
    ) && check(l, 35, Fma(3, 4, 0, 3)) && check(l, 36, Fma(2, 2, 3, 2)) && check(
        l,
        37,
        Coord(1, TidX),
    ) && check(l, 38, Label(3)) && check(l, 39, Compare(1, Lt, 1, 2)) && check(
        l,
        40,
        Test(1, true, 4),
    ) && check(l, 41, Mad(4, 0, w, 1)) && check(l, 42, Wide(4, 4, 2)) && check(l, 43, Plus(4, 0, 4))
        && check(l, 44, Widen(5, 0, 4)) && check(l, 45, Wide(5, 1, 2)) && check(
        l,
        46,
        Plus(5, 1, 5),
    ) && check(l, 47, Widen(6, 0, 5)) && check(l, 48, MulF(5, 5, 2)) && check(l, 49, MulF(5, 5, 6))
        && check(l, 50, Wide(6, 4, 2)) && check(l, 51, Plus(6, 2, 6)) && check(
        l,
        52,
        Narrow(6, 0, 5),
    ) && check(l, 53, AddImm(1, 1, 32)) && check(l, 54, Jump(3)) && check(l, 55, Label(4)) && check(
        l,
        56,
        Ret,
    )
}

} // verus!
