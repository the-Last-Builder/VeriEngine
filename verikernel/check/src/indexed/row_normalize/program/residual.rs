//! Instruction sequence, register budgets and control-flow targets.
use super::super::super::code::{Op::*, *};
use super::super::super::compare::check;
use super::*;
use verikernel_model::ir::SpecialReg::*;
use verikernel_model::launch::CmpOp::*;

verus! {

pub open spec fn residual(c: Config, p: &KernelProgram, l: Seq<FlatPtxLine>) -> bool {
    let w = c.width;
    let scale = c.bits();
    &&& p.reg_p_count >= 2
    &&& p.reg_h_count >= 1
    &&& p.reg_r_count >= 5
    &&& p.reg_rd_count >= 10
    &&& p.reg_f_count >= 9
    &&& l.len() == 66
    &&& address::prefix(l, 4)
    &&& at(l, 4, Coord(0, CtaIdY))
    &&& at(l, 5, Coord(1, TidX))
    &&& at(l, 6, Mov(2, w))
    &&& at(l, 7, Float(0, 0))
    &&& at(l, 8, Label(1))
    &&& at(l, 9, Compare(0, Lt, 1, 2))
    &&& at(l, 10, Test(0, true, 2))
    &&& at(l, 11, Mad(3, 0, w, 1))
    &&& at(l, 12, Wide(4, 3, 2))
    &&& at(l, 13, Plus(4, 0, 4))
    &&& at(l, 14, Widen(1, 0, 4))
    &&& at(l, 15, Wide(5, 3, 2))
    &&& at(l, 16, Plus(5, 2, 5))
    &&& at(l, 17, Widen(2, 0, 5))
    &&& at(l, 18, AddF(1, 1, 2))
    &&& at(l, 19, Fma(0, 1, 1, 0))
    &&& at(l, 20, AddImm(1, 1, 32))
    &&& at(l, 21, Jump(1))
    &&& at(l, 22, Label(2))
    &&& at(l, 23, Shuffle(3, 0, 1))
    &&& at(l, 24, AddF(0, 0, 3))
    &&& at(l, 25, Shuffle(3, 0, 2))
    &&& at(l, 26, AddF(0, 0, 3))
    &&& at(l, 27, Shuffle(3, 0, 4))
    &&& at(l, 28, AddF(0, 0, 3))
    &&& at(l, 29, Shuffle(3, 0, 8))
    &&& at(l, 30, AddF(0, 0, 3))
    &&& at(l, 31, Shuffle(3, 0, 16))
    &&& at(l, 32, AddF(0, 0, 3))
    &&& at(l, 33, ScaleF(0, 0, scale))
    &&& at(l, 34, Float(3, 0x37800000))
    &&& at(l, 35, AddF(0, 0, 3))
    &&& at(l, 36, Rsqrt(3, 0))
    &&& at(l, 37, Float(4, 0x3f000000))
    &&& at(l, 38, ScaleF(5, 3, 0xbf000000))
    &&& at(l, 39, MulF(0, 0, 3))
    &&& at(l, 40, Fma(4, 5, 0, 4))
    &&& at(l, 41, Fma(3, 3, 4, 3))
    &&& at(l, 42, Coord(1, TidX))
    &&& at(l, 43, Label(3))
    &&& at(l, 44, Compare(1, Lt, 1, 2))
    &&& at(l, 45, Test(1, true, 4))
    &&& at(l, 46, Mad(4, 0, w, 1))
    &&& at(l, 47, Wide(6, 4, 2))
    &&& at(l, 48, Plus(6, 0, 6))
    &&& at(l, 49, Widen(6, 0, 6))
    &&& at(l, 50, Wide(7, 4, 2))
    &&& at(l, 51, Plus(7, 2, 7))
    &&& at(l, 52, Widen(7, 0, 7))
    &&& at(l, 53, AddF(6, 6, 7))
    &&& at(l, 54, Wide(8, 1, 2))
    &&& at(l, 55, Plus(8, 1, 8))
    &&& at(l, 56, Widen(8, 0, 8))
    &&& at(l, 57, MulF(6, 6, 3))
    &&& at(l, 58, MulF(6, 6, 8))
    &&& at(l, 59, Wide(9, 4, 2))
    &&& at(l, 60, Plus(9, 3, 9))
    &&& at(l, 61, Narrow(9, 0, 6))
    &&& at(l, 62, AddImm(1, 1, 32))
    &&& at(l, 63, Jump(3))
    &&& at(l, 64, Label(4))
    &&& at(l, 65, Ret)
}

pub fn check_residual(c: Config, p: &KernelProgram, l: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> residual(c, p, l@),
{
    let w = c.width;
    let scale = if w == 128 {
        0x3c000000u32
    } else {
        0x39800000u32
    };
    p.reg_p_count >= 2 && p.reg_h_count >= 1 && p.reg_r_count >= 5 && p.reg_rd_count >= 10
        && p.reg_f_count >= 9 && l.len() == 66 && address::check(l, 4) && check(
        l,
        4,
        Coord(0, CtaIdY),
    ) && check(l, 5, Coord(1, TidX)) && check(l, 6, Mov(2, w)) && check(l, 7, Float(0, 0)) && check(
        l,
        8,
        Label(1),
    ) && check(l, 9, Compare(0, Lt, 1, 2)) && check(l, 10, Test(0, true, 2)) && check(
        l,
        11,
        Mad(3, 0, w, 1),
    ) && check(l, 12, Wide(4, 3, 2)) && check(l, 13, Plus(4, 0, 4)) && check(l, 14, Widen(1, 0, 4))
        && check(l, 15, Wide(5, 3, 2)) && check(l, 16, Plus(5, 2, 5)) && check(
        l,
        17,
        Widen(2, 0, 5),
    ) && check(l, 18, AddF(1, 1, 2)) && check(l, 19, Fma(0, 1, 1, 0)) && check(
        l,
        20,
        AddImm(1, 1, 32),
    ) && check(l, 21, Jump(1)) && check(l, 22, Label(2)) && check(l, 23, Shuffle(3, 0, 1)) && check(
        l,
        24,
        AddF(0, 0, 3),
    ) && check(l, 25, Shuffle(3, 0, 2)) && check(l, 26, AddF(0, 0, 3)) && check(
        l,
        27,
        Shuffle(3, 0, 4),
    ) && check(l, 28, AddF(0, 0, 3)) && check(l, 29, Shuffle(3, 0, 8)) && check(
        l,
        30,
        AddF(0, 0, 3),
    ) && check(l, 31, Shuffle(3, 0, 16)) && check(l, 32, AddF(0, 0, 3)) && check(
        l,
        33,
        ScaleF(0, 0, scale),
    ) && check(l, 34, Float(3, 0x37800000)) && check(l, 35, AddF(0, 0, 3)) && check(
        l,
        36,
        Rsqrt(3, 0),
    ) && check(l, 37, Float(4, 0x3f000000)) && check(l, 38, ScaleF(5, 3, 0xbf000000)) && check(
        l,
        39,
        MulF(0, 0, 3),
    ) && check(l, 40, Fma(4, 5, 0, 4)) && check(l, 41, Fma(3, 3, 4, 3)) && check(
        l,
        42,
        Coord(1, TidX),
    ) && check(l, 43, Label(3)) && check(l, 44, Compare(1, Lt, 1, 2)) && check(
        l,
        45,
        Test(1, true, 4),
    ) && check(l, 46, Mad(4, 0, w, 1)) && check(l, 47, Wide(6, 4, 2)) && check(l, 48, Plus(6, 0, 6))
        && check(l, 49, Widen(6, 0, 6)) && check(l, 50, Wide(7, 4, 2)) && check(
        l,
        51,
        Plus(7, 2, 7),
    ) && check(l, 52, Widen(7, 0, 7)) && check(l, 53, AddF(6, 6, 7)) && check(l, 54, Wide(8, 1, 2))
        && check(l, 55, Plus(8, 1, 8)) && check(l, 56, Widen(8, 0, 8)) && check(
        l,
        57,
        MulF(6, 6, 3),
    ) && check(l, 58, MulF(6, 6, 8)) && check(l, 59, Wide(9, 4, 2)) && check(l, 60, Plus(9, 3, 9))
        && check(l, 61, Narrow(9, 0, 6)) && check(l, 62, AddImm(1, 1, 32)) && check(l, 63, Jump(3))
        && check(l, 64, Label(4)) && check(l, 65, Ret)
}

} // verus!
