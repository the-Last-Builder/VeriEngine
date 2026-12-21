//! Bind all reachable operands of the in-place update, including the
//! fallback expression that reads the old state at the output coordinate.
use super::super::formula::{Node::*, *};
use super::*;
use verimath_model::opspec::BinaryOp::{Add, Eq, FloorDiv, Lt, Mod, Mul};

verus! {

pub open spec fn old_state(s: &OpSpec) -> bool {
    &&& has(s, 28, Axis(0))
    &&& has(s, 29, Length(6, 1))
    &&& has(s, 30, Binary(Mul, 28, 29))
    &&& has(s, 31, Axis(1))
    &&& has(s, 32, Binary(Add, 30, 31))
    &&& has(s, 33, Length(6, 2))
    &&& has(s, 34, Binary(Mul, 32, 33))
    &&& has(s, 35, Axis(2))
    &&& has(s, 36, Binary(Add, 34, 35))
    &&& has(s, 37, Length(6, 3))
    &&& has(s, 38, Binary(Mul, 36, 37))
    &&& has(s, 39, Axis(3))
    &&& has(s, 40, Binary(Add, 38, 39))
    &&& has(s, 41, Read(6, 40))
}

pub fn check_old_state(s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> old_state(s),
{
    check(s, 28, Axis(0)) && check(s, 29, Length(6, 1)) && check(s, 30, Binary(Mul, 28, 29))
        && check(s, 31, Axis(1)) && check(s, 32, Binary(Add, 30, 31)) && check(s, 33, Length(6, 2))
        && check(s, 34, Binary(Mul, 32, 33)) && check(s, 35, Axis(2)) && check(
        s,
        36,
        Binary(Add, 34, 35),
    ) && check(s, 37, Length(6, 3)) && check(s, 38, Binary(Mul, 36, 37)) && check(s, 39, Axis(3))
        && check(s, 40, Binary(Add, 38, 39)) && check(s, 41, Read(6, 40))
}

pub open spec fn paging(s: &OpSpec) -> bool {
    &&& has(s, 43, Integer(0))
    &&& has(s, 44, Read(3, 43))
    &&& has(s, 45, Integer(0))
    &&& has(s, 46, Read(4, 45))
    &&& has(s, 47, Integer(16))
    &&& has(s, 48, Binary(FloorDiv, 44, 47))
    &&& has(s, 49, Integer(8))
    &&& has(s, 50, Binary(Mul, 46, 49))
    &&& has(s, 51, Binary(Add, 50, 48))
    &&& has(s, 52, Read(5, 51))
    &&& has(s, 53, Integer(16))
    &&& has(s, 54, Binary(Mul, 52, 53))
    &&& has(s, 55, Integer(16))
    &&& has(s, 56, Binary(Mod, 44, 55))
    &&& has(s, 57, Binary(Add, 54, 56))
    &&& has(s, 58, Axis(0))
    &&& has(s, 59, Integer(16))
    &&& has(s, 60, Binary(Mul, 58, 59))
    &&& has(s, 61, Axis(1))
    &&& has(s, 62, Binary(Add, 60, 61))
}

pub fn check_paging(s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> paging(s),
{
    check(s, 43, Integer(0)) && check(s, 44, Read(3, 43)) && check(s, 45, Integer(0)) && check(
        s,
        46,
        Read(4, 45),
    ) && check(s, 47, Integer(16)) && check(s, 48, Binary(FloorDiv, 44, 47)) && check(
        s,
        49,
        Integer(8),
    ) && check(s, 50, Binary(Mul, 46, 49)) && check(s, 51, Binary(Add, 50, 48)) && check(
        s,
        52,
        Read(5, 51),
    ) && check(s, 53, Integer(16)) && check(s, 54, Binary(Mul, 52, 53)) && check(s, 55, Integer(16))
        && check(s, 56, Binary(Mod, 44, 55)) && check(s, 57, Binary(Add, 54, 56)) && check(
        s,
        58,
        Axis(0),
    ) && check(s, 59, Integer(16)) && check(s, 60, Binary(Mul, 58, 59)) && check(s, 61, Axis(1))
        && check(s, 62, Binary(Add, 60, 61))
}

pub open spec fn coordinates(s: &OpSpec) -> bool {
    &&& has(s, 63, Axis(2))
    &&& has(s, 64, Axis(3))
    &&& has(s, 65, Integer(256))
    &&& has(s, 66, Binary(Mul, 63, 65))
    &&& has(s, 67, Binary(Add, 66, 64))
    &&& has(s, 68, Read(0, 67))
    &&& has(s, 69, Integer(64))
    &&& has(s, 70, Binary(Add, 64, 69))
    &&& has(s, 71, Integer(128))
    &&& has(s, 72, Binary(Mod, 70, 71))
    &&& has(s, 73, Integer(256))
    &&& has(s, 74, Binary(Mul, 63, 73))
    &&& has(s, 75, Binary(Add, 74, 72))
    &&& has(s, 76, Read(0, 75))
    &&& has(s, 77, Integer(64))
    &&& has(s, 78, Binary(Mod, 64, 77))
    &&& has(s, 79, Integer(64))
    &&& has(s, 80, Binary(Mul, 44, 79))
    &&& has(s, 81, Binary(Add, 80, 78))
    &&& has(s, 82, Read(1, 81))
    &&& has(s, 83, Integer(64))
    &&& has(s, 84, Binary(Mul, 44, 83))
    &&& has(s, 85, Binary(Add, 84, 78))
    &&& has(s, 86, Read(2, 85))
}

pub fn check_coordinates(s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> coordinates(s),
{
    check(s, 63, Axis(2)) && check(s, 64, Axis(3)) && check(s, 65, Integer(256)) && check(
        s,
        66,
        Binary(Mul, 63, 65),
    ) && check(s, 67, Binary(Add, 66, 64)) && check(s, 68, Read(0, 67)) && check(s, 69, Integer(64))
        && check(s, 70, Binary(Add, 64, 69)) && check(s, 71, Integer(128)) && check(
        s,
        72,
        Binary(Mod, 70, 71),
    ) && check(s, 73, Integer(256)) && check(s, 74, Binary(Mul, 63, 73)) && check(
        s,
        75,
        Binary(Add, 74, 72),
    ) && check(s, 76, Read(0, 75)) && check(s, 77, Integer(64)) && check(s, 78, Binary(Mod, 64, 77))
        && check(s, 79, Integer(64)) && check(s, 80, Binary(Mul, 44, 79)) && check(
        s,
        81,
        Binary(Add, 80, 78),
    ) && check(s, 82, Read(1, 81)) && check(s, 83, Integer(64)) && check(s, 84, Binary(Mul, 44, 83))
        && check(s, 85, Binary(Add, 84, 78)) && check(s, 86, Read(2, 85))
}

pub open spec fn transform(s: &OpSpec) -> bool {
    &&& root(s, 6, 100)
    &&& has(s, 87, Literal(1, 0))
    &&& has(s, 88, Literal((-1) as i128, 0))
    &&& has(s, 89, Integer(64))
    &&& has(s, 90, Binary(Lt, 64, 89))
    &&& has(s, 91, Select(90, 88, 87))
    &&& has(s, 92, Binary(Mul, 68, 82))
    &&& has(s, 93, Binary(Mul, 91, 86))
    &&& has(s, 94, Binary(Mul, 76, 93))
    &&& has(s, 95, Binary(Add, 92, 94))
    &&& has(s, 96, Integer(128))
    &&& has(s, 97, Binary(Lt, 64, 96))
    &&& has(s, 98, Select(97, 95, 68))
    &&& has(s, 99, Binary(Eq, 62, 57))
    &&& has(s, 100, Select(99, 98, 41))
}

pub fn check_transform(s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> transform(s),
{
    output(s, 6, 100) && check(s, 87, Literal(1, 0)) && check(s, 88, Literal(-1, 0)) && check(
        s,
        89,
        Integer(64),
    ) && check(s, 90, Binary(Lt, 64, 89)) && check(s, 91, Select(90, 88, 87)) && check(
        s,
        92,
        Binary(Mul, 68, 82),
    ) && check(s, 93, Binary(Mul, 91, 86)) && check(s, 94, Binary(Mul, 76, 93)) && check(
        s,
        95,
        Binary(Add, 92, 94),
    ) && check(s, 96, Integer(128)) && check(s, 97, Binary(Lt, 64, 96)) && check(
        s,
        98,
        Select(97, 95, 68),
    ) && check(s, 99, Binary(Eq, 62, 57)) && check(s, 100, Select(99, 98, 41))
}

} // verus!
