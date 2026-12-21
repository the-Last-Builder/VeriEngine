//! Instruction sequence, register budgets and control-flow targets.
use super::super::code::{Op::*, *};
use super::super::compare::check;
use super::*;
use verikernel_model::ir::SpecialReg::*;

verus! {

pub open spec fn program(p: &KernelProgram, l: Seq<FlatPtxLine>) -> bool {
    &&& p.reg_h_count >= 1
    &&& p.reg_r_count >= 3
    &&& p.reg_rd_count >= 4
    &&& p.reg_f_count >= 5
    &&& l.len() == 28
    &&& address::prefix(l, 3)
    &&& at(l, 3, Coord(0, CtaIdX))
    &&& at(l, 4, Coord(1, CtaIdY))
    &&& at(l, 5, Coord(2, TidX))
    &&& at(l, 6, Mad(2, 0, 128, 2))
    &&& at(l, 7, Mad(2, 1, 12288, 2))
    &&& at(l, 8, Wide(3, 2, 2))
    &&& at(l, 9, Plus(0, 0, 3))
    &&& at(l, 10, Plus(1, 1, 3))
    &&& at(l, 11, Plus(2, 2, 3))
    &&& at(l, 12, Widen(0, 0, 0))
    &&& at(l, 13, Widen(1, 0, 1))
    &&& at(l, 14, Float(2, 0))
    &&& at(l, 15, Max(2, 0, 2))
    &&& at(l, 16, Float(3, 0xc0000000))
    &&& at(l, 17, Fma(0, 2, 3, 0))
    &&& at(l, 18, Log2Scale(3, 0))
    &&& at(l, 19, Exp2(3, 3))
    &&& at(l, 20, Float(4, 0x3f800000))
    &&& at(l, 21, AddF(4, 3, 4))
    &&& at(l, 22, Rcp(4, 4))
    &&& at(l, 23, MulF(4, 3, 4))
    &&& at(l, 24, Fma(0, 0, 4, 2))
    &&& at(l, 25, MulF(0, 0, 1))
    &&& at(l, 26, Narrow(2, 0, 0))
    &&& at(l, 27, Ret)
}

pub fn check_program(p: &KernelProgram, l: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> program(p, l@),
{
    p.reg_h_count >= 1 && p.reg_r_count >= 3 && p.reg_rd_count >= 4 && p.reg_f_count >= 5 && l.len()
        == 28 && address::check(l, 3) && check(l, 3, Coord(0, CtaIdX)) && check(
        l,
        4,
        Coord(1, CtaIdY),
    ) && check(l, 5, Coord(2, TidX)) && check(l, 6, Mad(2, 0, 128, 2)) && check(
        l,
        7,
        Mad(2, 1, 12288, 2),
    ) && check(l, 8, Wide(3, 2, 2)) && check(l, 9, Plus(0, 0, 3)) && check(l, 10, Plus(1, 1, 3))
        && check(l, 11, Plus(2, 2, 3)) && check(l, 12, Widen(0, 0, 0)) && check(
        l,
        13,
        Widen(1, 0, 1),
    ) && check(l, 14, Float(2, 0)) && check(l, 15, Max(2, 0, 2)) && check(
        l,
        16,
        Float(3, 0xc0000000),
    ) && check(l, 17, Fma(0, 2, 3, 0)) && check(l, 18, Log2Scale(3, 0)) && check(l, 19, Exp2(3, 3))
        && check(l, 20, Float(4, 0x3f800000)) && check(l, 21, AddF(4, 3, 4)) && check(
        l,
        22,
        Rcp(4, 4),
    ) && check(l, 23, MulF(4, 3, 4)) && check(l, 24, Fma(0, 0, 4, 2)) && check(l, 25, MulF(0, 0, 1))
        && check(l, 26, Narrow(2, 0, 0)) && check(l, 27, Ret)
}

} // verus!
