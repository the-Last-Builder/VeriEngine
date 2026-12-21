//! A Reduce node starts with the first term, without a synthetic zero.
//! Relate its environment and ordered steps to the row's sum of squares.
use super::super::formula as expr;
use super::*;
use verimath_model::opspec::BinaryOp::{Add, Mul};

verus! {

impl Row {
    pub open spec fn evaluated(self, j: int) -> expr::Evaluation {
        expr::evaluation(self.h, self.coords(j))
    }

    pub open spec fn described(self) -> bool {
        self.valid() && graph::graph(&self.h.s, self.c)
    }

    pub open spec fn term(self) -> u32 {
        if self.c.add {
            29u32
        } else {
            18u32
        }
    }

    pub open spec fn reduction(self) -> u32 {
        if self.c.add {
            30u32
        } else {
            19u32
        }
    }

    pub open spec fn remaining(self, j: int, n: nat) -> Value {
        eval_steps(
            &self.h.s,
            self.h.s.math.nodes@,
            &self.h.inp,
            self.coords(j),
            Seq::empty(),
            Some(ReduceKind::Sum),
            expr::id(self.term()),
            n as int,
            self.width(),
            Value::Real(self.sum(n)),
        )
    }
}

proof fn term(r: Row, j: int, i: int)
    requires
        r.described(),
        0 <= i < r.width(),
    ensures
        ({
            let e = expr::Evaluation { locals: seq![Value::Int(i)], ..r.evaluated(j) };
            e.node(r.term()) == Value::Real(r.square(i)) && value_valid(e.node(r.term()))
        }),
{
    hide(eval_node);
    hide(Storage::decode);
    let e = expr::Evaluation { locals: seq![Value::Int(i)], ..r.evaluated(j) };
    row::addressable(r, i);
    row::range(r, i);
    let n = r.c.width as i64;
    if r.c.add {
        expr::axis(e, 15, 0);
        expr::local(e, 19, 0);
        expr::integer(e, 20, n);
        expr::binary(e, 21, Mul, 15, 20);
        expr::binary(e, 22, Add, 21, 19);
        expr::read(e, 23, 22, r.data(0, i));
        expr::integer(e, 24, n);
        expr::binary(e, 25, Mul, 15, 24);
        expr::binary(e, 26, Add, 25, 19);
        expr::read(e, 27, 26, r.data(2, i));
        expr::binary(e, 28, Add, 23, 27);
        expr::binary(e, 29, Mul, 28, 28);
    } else {
        expr::axis(e, 9, 0);
        expr::local(e, 13, 0);
        expr::integer(e, 14, n);
        expr::binary(e, 15, Mul, 9, 14);
        expr::binary(e, 16, Add, 15, 13);
        expr::read(e, 17, 16, r.data(0, i));
        expr::binary(e, 18, Mul, 17, 17);
    }
}

proof fn reduce(r: Row, j: int, n: nat)
    requires
        r.described(),
        n <= r.c.width,
    ensures
        r.remaining(j, n) == Value::Real(r.total()),
    decreases r.c.width - n,
{
    hide(graph::graph);
    hide(Row::square);
    reveal_with_fuel(eval_steps, 2);
    if n < r.c.width {
        term(r, j, n as int);
        row::prefix(r, n + 1);
        let frame = seq![Value::Int(n as int)];
        assert(frame + Seq::<Value>::empty() =~= frame);
        let v = Value::Real(r.sum(n + 1));
        assert(value_valid(v));
        assert(eval_node(
            &r.h.s,
            r.h.s.math.nodes@,
            &r.h.inp,
            r.coords(j),
            frame + Seq::empty(),
            &expr::id(r.term()),
        ) == Value::Real(r.square(n as int)));
        assert(value_valid(Value::Real(r.square(n as int))));
        assert(combine_reduce(
            ReduceKind::Sum,
            Value::Real(r.sum(n)),
            Value::Real(r.square(n as int)),
        ) == v);
        assert(r.remaining(j, n) == r.remaining(j, n + 1));
        reduce(r, j, n + 1);
    }
}

proof fn start(e: expr::Evaluation, out: u32, lo: u32, hi: u32, k: u32)
    requires
        e.uses(out, expr::Node::Sum(lo, hi, k)),
        e.node(lo) == Value::Int(0),
        e.node(hi) is Int,
        e.node(hi)->Int_0 > 1,
        value_valid((expr::Evaluation { locals: seq![Value::Int(0)] + e.locals, ..e }).node(k)),
    ensures
        e.node(out) == eval_steps(
            &e.grid.s,
            e.grid.s.math.nodes@,
            &e.grid.inp,
            e.coords,
            e.locals,
            Some(ReduceKind::Sum),
            expr::id(k),
            1,
            e.node(hi)->Int_0,
            (expr::Evaluation { locals: seq![Value::Int(0)] + e.locals, ..e }).node(k),
        ),
{
    hide(value_valid);
    expr::lookup(e, out, expr::Node::Sum(lo, hi, k));
}

pub proof fn evaluate(r: Row, j: int)
    requires
        r.described(),
    ensures
        r.evaluated(j).node(r.reduction()) == Value::Real(r.total()),
{
    hide(Row::square);
    hide(eval_node);
    let e = r.evaluated(j);
    let n = r.c.width as i64;
    if r.c.add {
        expr::integer(e, 17, n);
        expr::integer(e, 18, 0);
        expr::lookup(e, 30, expr::Node::Sum(18, 17, 29));
    } else {
        expr::integer(e, 11, n);
        expr::integer(e, 12, 0);
        expr::lookup(e, 19, expr::Node::Sum(12, 11, 18));
    }
    row::prefix(r, 0);
    row::prefix(r, 1);
    assert(r.sum(1) == r.square(0));
    term(r, j, 0);
    let first = seq![Value::Int(0)];
    assert(first + Seq::<Value>::empty() =~= first);
    assert(eval_node(
        &r.h.s,
        r.h.s.math.nodes@,
        &r.h.inp,
        r.coords(j),
        first + Seq::empty(),
        &expr::id(r.term()),
    ) == Value::Real(r.sum(1)));
    assert(value_valid(Value::Real(r.sum(1))));
    reduce(r, j, 1);
    if r.c.add {
        start(e, 30, 18, 17, 29);
    } else {
        start(e, 19, 12, 11, 18);
    }
    assert(e.node(r.reduction()) == r.remaining(j, 1));
}

} // verus!
