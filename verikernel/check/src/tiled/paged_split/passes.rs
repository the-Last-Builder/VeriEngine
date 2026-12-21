//! The score computation is identical for the maximum and accumulation
//! passes. Only local registers and loop labels differ.
use crate::tiled::tail_gemm::{grid::*, op::*};
verus! {

#[derive(Clone,Copy)]
pub struct Pass {
    pub head: u32,
    pub done: u32,
    pub join: u32,
    pub dot: u32,
    pub end: u32,
    pub test: u32,
    pub valid: u32,
    pub more: u32,
    pub page: u32,
    pub d: u32,
    pub table: u32,
    pub keys: u32,
    pub delta: u32,
    pub left: u32,
    pub right: u32,
    pub score: u32,
    pub value: u32,
    pub x: u32,
    pub y: u32,
}

pub open spec fn pass_at(second: bool) -> Pass {
    if second {
        Pass {
            head: 6,
            done: 7,
            join: 8,
            dot: 9,
            end: 10,
            test: 3,
            valid: 4,
            more: 5,
            page: 20,
            d: 21,
            table: 13,
            keys: 14,
            delta: 15,
            left: 16,
            right: 17,
            score: 7,
            value: 8,
            x: 9,
            y: 10,
        }
    } else {
        Pass {
            head: 1,
            done: 2,
            join: 3,
            dot: 4,
            end: 5,
            test: 0,
            valid: 1,
            more: 2,
            page: 18,
            d: 19,
            table: 8,
            keys: 9,
            delta: 10,
            left: 11,
            right: 12,
            score: 1,
            value: 2,
            x: 3,
            y: 4,
        }
    }
}

pub(super) fn pass_registers(second: bool) -> (p: Pass)
    ensures
        p == pass_at(second),
{
    if second {
        Pass {
            head: 6,
            done: 7,
            join: 8,
            dot: 9,
            end: 10,
            test: 3,
            valid: 4,
            more: 5,
            page: 20,
            d: 21,
            table: 13,
            keys: 14,
            delta: 15,
            left: 16,
            right: 17,
            score: 7,
            value: 8,
            x: 9,
            y: 10,
        }
    } else {
        Pass {
            head: 1,
            done: 2,
            join: 3,
            dot: 4,
            end: 5,
            test: 0,
            valid: 1,
            more: 2,
            page: 18,
            d: 19,
            table: 8,
            keys: 9,
            delta: 10,
            left: 11,
            right: 12,
            score: 1,
            value: 2,
            x: 3,
            y: 4,
        }
    }
}

#[verifier::opaque]
pub open spec fn control(ls: Seq<FlatPtxLine>, q: Pass, pc: usize) -> bool {
    &&& Op::Label(q.head).at(ls, pc as int)
    &&& Op::Lt(q.test, 17, 8).at(ls, pc + 1)
    &&& Op::Unless(q.test, q.done).at(ls, pc + 2)
}

#[verifier::opaque]
pub open spec fn table(ls: Seq<FlatPtxLine>, q: Pass, pc: usize) -> bool {
    &&& Op::Shift(q.page, 17, 4).at(ls, pc + 3)
    &&& Op::Stride(q.page, 5, 256, q.page).at(ls, pc + 4)
    &&& Op::Wide(q.table, q.page, 4).at(ls, pc + 5)
    &&& Op::AddPtr(q.table, 3, q.table).at(ls, pc + 6)
    &&& Op::ReadInt(q.page, q.table).at(ls, pc + 7)
    &&& Op::Lt(q.valid, q.page, 16).at(ls, pc + 8)
    &&& Op::Const(q.score, 0).at(ls, pc + 9)
    &&& Op::Const(q.value, 0).at(ls, pc + 10)
    &&& Op::Unless(q.valid, q.join).at(ls, pc + 11)
}

#[verifier::opaque]
pub open spec fn key_address(ls: Seq<FlatPtxLine>, q: Pass, pc: usize) -> bool {
    &&& Op::Mask(q.d, 17, 15).at(ls, pc + 12)
    &&& Op::Stride(q.page, q.page, 2, 7).at(ls, pc + 13)
    &&& Op::Stride(q.page, q.page, 16, q.d).at(ls, pc + 14)
    &&& Op::Wide(q.keys, q.page, 256).at(ls, pc + 15)
    &&& Op::AddPtr(q.keys, 1, q.keys).at(ls, pc + 16)
    &&& Op::Imm(q.d, 0).at(ls, pc + 17)
}

#[verifier::opaque]
pub open spec fn dot_control(ls: Seq<FlatPtxLine>, q: Pass, pc: usize) -> bool {
    &&& Op::Label(q.dot).at(ls, pc + 18)
    &&& Op::Lt(q.more, q.d, 15).at(ls, pc + 19)
    &&& Op::Unless(q.more, q.end).at(ls, pc + 20)
}

#[verifier::opaque]
pub open spec fn features(ls: Seq<FlatPtxLine>, q: Pass, pc: usize) -> bool {
    &&& Op::Wide(q.delta, q.d, 2).at(ls, pc + 21)
    &&& Op::AddPtr(q.left, 7, q.delta).at(ls, pc + 22)
    &&& Op::AddPtr(q.right, q.keys, q.delta).at(ls, pc + 23)
    &&& Op::Bf16(q.x, q.left).at(ls, pc + 24)
    &&& Op::Bf16(q.y, q.right).at(ls, pc + 25)
    &&& Op::Fma(q.score, q.x, q.y, q.score).at(ls, pc + 26)
    &&& Op::Inc(q.d, q.d, 1).at(ls, pc + 27)
    &&& Op::Goto(q.dot).at(ls, pc + 28)
}

#[verifier::opaque]
pub open spec fn scaled(ls: Seq<FlatPtxLine>, q: Pass, pc: usize) -> bool {
    &&& Op::Label(q.end).at(ls, pc + 29)
    &&& Op::InvRoot(q.score, q.score).at(ls, pc + 30)
}

pub open spec fn pass(ls: Seq<FlatPtxLine>, q: Pass, pc: usize) -> bool {
    &&& control(ls, q, pc)
    &&& table(ls, q, pc)
    &&& key_address(ls, q, pc)
    &&& dot_control(ls, q, pc)
    &&& features(ls, q, pc)
    &&& scaled(ls, q, pc)
}

pub(super) fn check_pass(ls: &[FlatPtxLine], q: Pass, pc: usize) -> (ok: bool)
    requires
        pc <= 100,
    ensures
        ok ==> pass(ls@, q, pc),
{
    proof {
        reveal(control);
        reveal(table);
        reveal(key_address);
        reveal(dot_control);
        reveal(features);
        reveal(scaled);
    }
    Op::Label(q.head).matches(ls, pc) && Op::Lt(q.test, 17, 8).matches(ls, pc + 1) && Op::Unless(
        q.test,
        q.done,
    ).matches(ls, pc + 2) && Op::Shift(q.page, 17, 4).matches(ls, pc + 3) && Op::Stride(
        q.page,
        5,
        256,
        q.page,
    ).matches(ls, pc + 4) && Op::Wide(q.table, q.page, 4).matches(ls, pc + 5) && Op::AddPtr(
        q.table,
        3,
        q.table,
    ).matches(ls, pc + 6) && Op::ReadInt(q.page, q.table).matches(ls, pc + 7) && Op::Lt(
        q.valid,
        q.page,
        16,
    ).matches(ls, pc + 8) && Op::Const(q.score, 0).matches(ls, pc + 9) && Op::Const(
        q.value,
        0,
    ).matches(ls, pc + 10) && Op::Unless(q.valid, q.join).matches(ls, pc + 11) && Op::Mask(
        q.d,
        17,
        15,
    ).matches(ls, pc + 12) && Op::Stride(q.page, q.page, 2, 7).matches(ls, pc + 13) && Op::Stride(
        q.page,
        q.page,
        16,
        q.d,
    ).matches(ls, pc + 14) && Op::Wide(q.keys, q.page, 256).matches(ls, pc + 15) && Op::AddPtr(
        q.keys,
        1,
        q.keys,
    ).matches(ls, pc + 16) && Op::Imm(q.d, 0).matches(ls, pc + 17) && Op::Label(q.dot).matches(
        ls,
        pc + 18,
    ) && Op::Lt(q.more, q.d, 15).matches(ls, pc + 19) && Op::Unless(q.more, q.end).matches(
        ls,
        pc + 20,
    ) && Op::Wide(q.delta, q.d, 2).matches(ls, pc + 21) && Op::AddPtr(q.left, 7, q.delta).matches(
        ls,
        pc + 22,
    ) && Op::AddPtr(q.right, q.keys, q.delta).matches(ls, pc + 23) && Op::Bf16(q.x, q.left).matches(
        ls,
        pc + 24,
    ) && Op::Bf16(q.y, q.right).matches(ls, pc + 25) && Op::Fma(q.score, q.x, q.y, q.score).matches(
        ls,
        pc + 26,
    ) && Op::Inc(q.d, q.d, 1).matches(ls, pc + 27) && Op::Goto(q.dot).matches(ls, pc + 28)
        && Op::Label(q.end).matches(ls, pc + 29) && Op::InvRoot(q.score, q.score).matches(
        ls,
        pc + 30,
    )
}

} // verus!
