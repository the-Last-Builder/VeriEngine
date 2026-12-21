//! Sum each squared input over the entire row, then apply the reciprocal
//! root and the per-channel scale. Link every read to its coordinate.
use super::super::formula::{Node::*, *};
use super::*;
use verimath_model::opspec::BinaryOp::*;

verus! {

pub open spec fn plain(s: &OpSpec, c: Config) -> bool {
    let exp = c.exponent();
    &&& root(s, 2, 31)
    &&& has(s, 9, Axis(0))
    &&& has(s, 10, Axis(1))
    &&& has(s, 11, Integer(c.width as i64))
    &&& has(s, 12, Integer(0))
    &&& has(s, 13, Local(0))
    &&& has(s, 14, Integer(c.width as i64))
    &&& has(s, 15, Binary(Mul, 9, 14))
    &&& has(s, 16, Binary(Add, 15, 13))
    &&& has(s, 17, Read(0, 16))
    &&& has(s, 18, Binary(Mul, 17, 17))
    &&& has(s, 19, Sum(12, 11, 18))
    &&& has(s, 20, Literal(1, exp))
    &&& has(s, 21, Binary(Mul, 19, 20))
    &&& has(s, 22, Literal(1, (-16) as i64))
    &&& has(s, 23, Binary(Add, 21, 22))
    &&& has(s, 24, Rsqrt(23))
    &&& has(s, 25, Integer(c.width as i64))
    &&& has(s, 26, Binary(Mul, 9, 25))
    &&& has(s, 27, Binary(Add, 26, 10))
    &&& has(s, 28, Read(0, 27))
    &&& has(s, 29, Binary(Mul, 28, 24))
    &&& has(s, 30, Read(1, 10))
    &&& has(s, 31, Binary(Mul, 29, 30))
}

pub fn check_plain(s: &OpSpec, c: Config) -> (ok: bool)
    ensures
        ok ==> plain(s, c),
{
    let exp = if c.width == 128 {
        -7i64
    } else {
        -12i64
    };
    output(s, 2, 31) && check(s, 9, Axis(0)) && check(s, 10, Axis(1)) && check(
        s,
        11,
        Integer(c.width as i64),
    ) && check(s, 12, Integer(0)) && check(s, 13, Local(0)) && check(s, 14, Integer(c.width as i64))
        && check(s, 15, Binary(Mul, 9, 14)) && check(s, 16, Binary(Add, 15, 13)) && check(
        s,
        17,
        Read(0, 16),
    ) && check(s, 18, Binary(Mul, 17, 17)) && check(s, 19, Sum(12, 11, 18)) && check(
        s,
        20,
        Literal(1, exp),
    ) && check(s, 21, Binary(Mul, 19, 20)) && check(s, 22, Literal(1, -16)) && check(
        s,
        23,
        Binary(Add, 21, 22),
    ) && check(s, 24, Rsqrt(23)) && check(s, 25, Integer(c.width as i64)) && check(
        s,
        26,
        Binary(Mul, 9, 25),
    ) && check(s, 27, Binary(Add, 26, 10)) && check(s, 28, Read(0, 27)) && check(
        s,
        29,
        Binary(Mul, 28, 24),
    ) && check(s, 30, Read(1, 10)) && check(s, 31, Binary(Mul, 29, 30))
}

pub open spec fn residual(s: &OpSpec, c: Config) -> bool {
    let exp = c.exponent();
    &&& root(s, 3, 47)
    &&& has(s, 15, Axis(0))
    &&& has(s, 16, Axis(1))
    &&& has(s, 17, Integer(c.width as i64))
    &&& has(s, 18, Integer(0))
    &&& has(s, 19, Local(0))
    &&& has(s, 20, Integer(c.width as i64))
    &&& has(s, 21, Binary(Mul, 15, 20))
    &&& has(s, 22, Binary(Add, 21, 19))
    &&& has(s, 23, Read(0, 22))
    &&& has(s, 24, Integer(c.width as i64))
    &&& has(s, 25, Binary(Mul, 15, 24))
    &&& has(s, 26, Binary(Add, 25, 19))
    &&& has(s, 27, Read(2, 26))
    &&& has(s, 28, Binary(Add, 23, 27))
    &&& has(s, 29, Binary(Mul, 28, 28))
    &&& has(s, 30, Sum(18, 17, 29))
    &&& has(s, 31, Literal(1, exp))
    &&& has(s, 32, Binary(Mul, 30, 31))
    &&& has(s, 33, Literal(1, (-16) as i64))
    &&& has(s, 34, Binary(Add, 32, 33))
    &&& has(s, 35, Rsqrt(34))
    &&& has(s, 36, Integer(c.width as i64))
    &&& has(s, 37, Binary(Mul, 15, 36))
    &&& has(s, 38, Binary(Add, 37, 16))
    &&& has(s, 39, Read(0, 38))
    &&& has(s, 40, Integer(c.width as i64))
    &&& has(s, 41, Binary(Mul, 15, 40))
    &&& has(s, 42, Binary(Add, 41, 16))
    &&& has(s, 43, Read(2, 42))
    &&& has(s, 44, Binary(Add, 39, 43))
    &&& has(s, 45, Binary(Mul, 44, 35))
    &&& has(s, 46, Read(1, 16))
    &&& has(s, 47, Binary(Mul, 45, 46))
}

pub fn check_residual(s: &OpSpec, c: Config) -> (ok: bool)
    ensures
        ok ==> residual(s, c),
{
    let exp = if c.width == 128 {
        -7i64
    } else {
        -12i64
    };
    output(s, 3, 47) && check(s, 15, Axis(0)) && check(s, 16, Axis(1)) && check(
        s,
        17,
        Integer(c.width as i64),
    ) && check(s, 18, Integer(0)) && check(s, 19, Local(0)) && check(s, 20, Integer(c.width as i64))
        && check(s, 21, Binary(Mul, 15, 20)) && check(s, 22, Binary(Add, 21, 19)) && check(
        s,
        23,
        Read(0, 22),
    ) && check(s, 24, Integer(c.width as i64)) && check(s, 25, Binary(Mul, 15, 24)) && check(
        s,
        26,
        Binary(Add, 25, 19),
    ) && check(s, 27, Read(2, 26)) && check(s, 28, Binary(Add, 23, 27)) && check(
        s,
        29,
        Binary(Mul, 28, 28),
    ) && check(s, 30, Sum(18, 17, 29)) && check(s, 31, Literal(1, exp)) && check(
        s,
        32,
        Binary(Mul, 30, 31),
    ) && check(s, 33, Literal(1, -16)) && check(s, 34, Binary(Add, 32, 33)) && check(
        s,
        35,
        Rsqrt(34),
    ) && check(s, 36, Integer(c.width as i64)) && check(s, 37, Binary(Mul, 15, 36)) && check(
        s,
        38,
        Binary(Add, 37, 16),
    ) && check(s, 39, Read(0, 38)) && check(s, 40, Integer(c.width as i64)) && check(
        s,
        41,
        Binary(Mul, 15, 40),
    ) && check(s, 42, Binary(Add, 41, 16)) && check(s, 43, Read(2, 42)) && check(
        s,
        44,
        Binary(Add, 39, 43),
    ) && check(s, 45, Binary(Mul, 44, 35)) && check(s, 46, Read(1, 16)) && check(
        s,
        47,
        Binary(Mul, 45, 46),
    )
}

pub open spec fn graph(s: &OpSpec, c: Config) -> bool {
    if c.add {
        residual(s, c)
    } else {
        plain(s, c)
    }
}

pub fn recognize(s: &OpSpec, c: Config) -> (ok: bool)
    ensures
        ok ==> graph(s, c),
{
    if c.add {
        check_residual(s, c)
    } else {
        check_plain(s, c)
    }
}

} // verus!
