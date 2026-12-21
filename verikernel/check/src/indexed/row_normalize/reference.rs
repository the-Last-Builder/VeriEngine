//! Evaluate the shifted root and the pointwise output in the user's graph.
use super::super::formula as expr;
use super::root::*;
use super::*;
use quantity::Quantity;
use verimath_check::model_proofs::opspec::value::*;
use verimath_model::opspec::BinaryOp::{Add, Mul};

verus! {

pub proof fn constants(c: Config)
    requires
        c.valid(),
    ensures
        real_dy(CoreDy { m: 1, e: c.exponent() }) == c.scale(),
        real_dy(EPS) == 1real / 65536real,
        real_dy(REL) == 65real / 16384real,
        Storage::F32.finite(c.bits() as int),
        value(c.bits() as int) == c.scale(),
        Storage::F32.finite(0x37800000),
        value(0x37800000) == 1real / 65536real,
{
    lemma_dy_scale(CoreDy { m: 1, e: c.exponent() });
    lemma_dy_scale(EPS);
    lemma_dy_scale(REL);
    reveal(vstd::arithmetic::power::pow);
    assert(two(-16) == 1real / 65536real && two(-14) == 1real / 16384real) by (compute);
    assert(Storage::F32.finite(0x37800000) && value(0x37800000) == 1real / 65536real) by (compute);
    if c.width == 128 {
        assert(two(-7) == 1real / 128real && Storage::F32.finite(0x3c000000) && value(0x3c000000)
            == 1real / 128real) by (compute);
    } else {
        assert(two(-12) == 1real / 4096real && Storage::F32.finite(0x39800000) && value(0x39800000)
            == 1real / 4096real) by (compute);
    }
}

proof fn sqrt(e: expr::Evaluation, k: u32, i: u32, n: Number)
    requires
        e.uses(k, expr::Node::Rsqrt(i)),
        e.node(i) == Value::Real(n),
        n.valid,
        n.x > 0real,
    ensures
        e.node(k) == Quantity::exact(inverse(n.x)).value(),
{
    expr::lookup(e, k, expr::Node::Rsqrt(i));
    identity(n.x);
    assert(e.node(k) == eval_unary(UnaryOp::Rsqrt, e.node(i)));
}

proof fn inverse_mean(r: Row, j: int)
    requires
        r.described(),
    ensures
        r.evaluated(j).node(
            if r.c.add {
                35u32
            } else {
                24u32
            },
        ) == Quantity::exact(inverse(r.mean())).value(),
{
    hide(eval_node);
    hide(inverse);
    let e = r.evaluated(j);
    reduction::evaluate(r, j);
    constants(r.c);
    row::total(r);
    let q = r.total().times(exact(r.c.scale())).plus(exact(1real / 65536real));
    if r.c.add {
        expr::literal(e, 31, 1, r.c.exponent());
        expr::binary(e, 32, Mul, 30, 31);
        expr::literal(e, 33, 1, EPS.e);
        expr::binary(e, 34, Add, 32, 33);
        sqrt(e, 35, 34, q);
    } else {
        expr::literal(e, 20, 1, r.c.exponent());
        expr::binary(e, 21, Mul, 19, 20);
        expr::literal(e, 22, 1, EPS.e);
        expr::binary(e, 23, Add, 21, 22);
        sqrt(e, 24, 23, q);
    }
}

pub proof fn output(r: Row, j: int)
    requires
        r.described(),
        0 <= j < r.width(),
    ensures
        eval_expr(&r.h.s, &r.h.inp, r.coords(j), Seq::empty(), &r.h.s.math.outputs@[0].body)
            == r.projection(j).value(),
{
    hide(eval_node);
    hide(Storage::decode);
    hide(inverse);
    let e = r.evaluated(j);
    let n = r.c.width as i64;
    inverse_mean(r, j);
    row::addressable(r, j);
    projection::apply(r, j);
    if r.c.add {
        expr::axis(e, 15, 0);
        expr::axis(e, 16, 1);
        expr::integer(e, 36, n);
        expr::binary(e, 37, Mul, 15, 36);
        expr::binary(e, 38, Add, 37, 16);
        expr::read(e, 39, 38, r.data(0, j));
        expr::integer(e, 40, n);
        expr::binary(e, 41, Mul, 15, 40);
        expr::binary(e, 42, Add, 41, 16);
        expr::read(e, 43, 42, r.data(2, j));
        expr::binary(e, 44, Add, 39, 43);
        assert(e.node(44) == Value::Real(r.input(j)));
        expr::binary(e, 45, Mul, 44, 35);
        expr::read(e, 46, 16, r.weight(j));
        expr::binary(e, 47, Mul, 45, 46);
    } else {
        expr::axis(e, 9, 0);
        expr::axis(e, 10, 1);
        expr::integer(e, 25, n);
        expr::binary(e, 26, Mul, 9, 25);
        expr::binary(e, 27, Add, 26, 10);
        expr::read(e, 28, 27, r.data(0, j));
        expr::binary(e, 29, Mul, 28, 24);
        expr::read(e, 30, 10, r.weight(j));
        expr::binary(e, 31, Mul, 29, 30);
    }
}

} // verus!
