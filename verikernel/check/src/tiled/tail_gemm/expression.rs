//! Project reachable DSL expressions through the checked mathematical DAG.
//! Node numbering and common subexpression sharing do not affect the match.
use super::grid::*;
use crate::tiled::contraction_eval::*;
use verimath_model::opspec::{BinaryOp, Expr, ValueId};

verus! {

pub(crate) fn node(ns: &[Expr], v: ValueId) -> (res: Option<Expr>)
    requires
        graph_ordered(ns@),
    ensures
        res == node_at(ns@, v),
{
    if v.output != 0 || v.node as usize >= ns.len() {
        None
    } else {
        Some(ns[v.node as usize])
    }
}

pub(crate) fn parse_sum(ns: &[Expr], v: ValueId) -> (res: Option<(ValueId, ValueId)>)
    requires
        graph_ordered(ns@),
    ensures
        res is Some ==> node_at(ns@, v) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: res->Some_0.0, rhs: res->Some_0.1 },
        ),
{
    let Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs } = node(ns, v)? else {
        return None;
    };
    Some((lhs, rhs))
}

pub(crate) fn parse_product(ns: &[Expr], v: ValueId) -> (res: Option<(ValueId, ValueId)>)
    requires
        graph_ordered(ns@),
    ensures
        res is Some ==> node_at(ns@, v) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: res->Some_0.0, rhs: res->Some_0.1 },
        ),
{
    let Expr::Binary { binary_op: BinaryOp::Mul, lhs, rhs } = node(ns, v)? else {
        return None;
    };
    Some((lhs, rhs))
}

pub ghost struct Evaluation {
    pub inp: InputState,
    pub pos: Shape,
    pub locals: Seq<Value>,
}

impl Evaluation {
    pub open spec fn eval(self, s: &OpSpec, v: ValueId) -> Value {
        eval_expr(s, &self.inp, self.pos, self.locals, &v)
    }
}

pub proof fn binary(s: &OpSpec, e: Evaluation, v: ValueId, op: BinaryOp, a: ValueId, b: ValueId)
    requires
        node_at(s.math.nodes@, v) == Some(Expr::Binary { binary_op: op, lhs: a, rhs: b }),
        !(op is And) && !(op is Or),
    ensures
        e.eval(s, v) == eval_binary(op, e.eval(s, a), e.eval(s, b)),
{
}

pub proof fn lookup(s: &OpSpec, e: Evaluation, v: ValueId, b: u32, idx: ValueId, q: Shape)
    requires
        node_at(s.math.nodes@, v) == Some(Expr::Read { buf: b, index: idx }),
        input_valid(s, &e.inp),
        b < s.domain.buffers@.len(),
        access_at(s, b as int) == Some(Access::In),
        q.len() > 0,
        inside(buffer_shape(s, &e.inp, b as int), q),
        e.eval(s, idx) == Value::Int(horner_flat(buffer_shape(s, &e.inp, b as int), q)),
    ensures
        e.eval(s, v) == decode_bits_value(
            buffer_dtype_at(s, b as int),
            old_bits(&e.inp, b as int, q),
        ),
        input_bits_value_ok(
            buffer_dtype_at(s, b as int),
            old_bits(&e.inp, b as int, q),
            s.domain.buffers@[b as int].value_range,
        ),
{
    let sh = buffer_shape(s, &e.inp, b as int);
    let t = (e.inp.tensors)(b);
    assert(buffer_input_ok(s, &e.inp, b as int));
    lemma_horner_coord(sh, q);
    assert(t.get(q) == (t.at)(q));
    assert(readable_buffer(s, b as int));
}

} // verus!
