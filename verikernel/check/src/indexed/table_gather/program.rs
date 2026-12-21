//! Instruction sequence, register budgets and control-flow targets.
use super::super::code::{Op::*, *};
use super::super::compare::check;
use super::*;
use verikernel_model::ir::SpecialReg::*;
use verikernel_model::launch::CmpOp::*;

verus! {

pub open spec fn program(p: &KernelProgram, l: Seq<FlatPtxLine>) -> bool {
    &&& p.reg_p_count >= 1
    &&& p.reg_h_count >= 1
    &&& p.reg_r_count >= 6
    &&& p.reg_rd_count >= 6
    &&& p.reg_f_count >= 1
    &&& l.len() == 25
    &&& address::prefix(l, 3)
    &&& at(l, 3, Dim(0, 3))
    &&& at(l, 4, Coord(1, CtaIdX))
    &&& at(l, 5, Coord(2, CtaIdY))
    &&& at(l, 6, Coord(3, TidX))
    &&& at(l, 7, Coord(4, TidY))
    &&& at(l, 8, Mad(3, 1, 32, 3))
    &&& at(l, 9, Mad(4, 2, 4, 4))
    &&& at(l, 10, Compare(0, Lt, 4, 0))
    &&& at(l, 11, Test(0, true, 1))
    &&& at(l, 12, Wide(3, 4, 4))
    &&& at(l, 13, Plus(3, 1, 3))
    &&& at(l, 14, LoadIndex(5, 3))
    &&& at(l, 15, Mad(5, 5, 4096, 3))
    &&& at(l, 16, Wide(4, 5, 2))
    &&& at(l, 17, Plus(4, 0, 4))
    &&& at(l, 18, Widen(0, 0, 4))
    &&& at(l, 19, Mad(5, 4, 4096, 3))
    &&& at(l, 20, Wide(5, 5, 2))
    &&& at(l, 21, Plus(5, 2, 5))
    &&& at(l, 22, Narrow(5, 0, 0))
    &&& at(l, 23, Label(1))
    &&& at(l, 24, Ret)
}

pub fn check_program(p: &KernelProgram, l: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> program(p, l@),
{
    p.reg_p_count >= 1 && p.reg_h_count >= 1 && p.reg_r_count >= 6 && p.reg_rd_count >= 6
        && p.reg_f_count >= 1 && l.len() == 25 && address::check(l, 3) && check(l, 3, Dim(0, 3))
        && check(l, 4, Coord(1, CtaIdX)) && check(l, 5, Coord(2, CtaIdY)) && check(
        l,
        6,
        Coord(3, TidX),
    ) && check(l, 7, Coord(4, TidY)) && check(l, 8, Mad(3, 1, 32, 3)) && check(
        l,
        9,
        Mad(4, 2, 4, 4),
    ) && check(l, 10, Compare(0, Lt, 4, 0)) && check(l, 11, Test(0, true, 1)) && check(
        l,
        12,
        Wide(3, 4, 4),
    ) && check(l, 13, Plus(3, 1, 3)) && check(l, 14, LoadIndex(5, 3)) && check(
        l,
        15,
        Mad(5, 5, 4096, 3),
    ) && check(l, 16, Wide(4, 5, 2)) && check(l, 17, Plus(4, 0, 4)) && check(l, 18, Widen(0, 0, 4))
        && check(l, 19, Mad(5, 4, 4096, 3)) && check(l, 20, Wide(5, 5, 2)) && check(
        l,
        21,
        Plus(5, 2, 5),
    ) && check(l, 22, Narrow(5, 0, 0)) && check(l, 23, Label(1)) && check(l, 24, Ret)
}

} // verus!
