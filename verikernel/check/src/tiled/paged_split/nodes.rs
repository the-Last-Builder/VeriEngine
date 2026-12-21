//! Row-major reads in the bit evaluator and in the graph's exact evaluator.
//! Decompose indices from the output backwards, independent of node numbers.
use crate::tiled::contraction_eval::*;
pub(super) use crate::tiled::tail_gemm::expression::*;
pub use crate::tiled::tail_gemm::grid::*;
use verimath_model::graph::{self, IdealTensor};
pub use verimath_model::opspec::{BinaryOp, Expr, UnaryOp, ValueId};

verus! {

pub ghost struct Frame {
    pub arg: Evaluation,
    pub ideal: Option<spec_fn(u32) -> IdealTensor>,
}

impl Frame {
    pub open spec fn eval(self, s: &OpSpec, v: ValueId) -> Value {
        let a = self.arg;
        match self.ideal {
            None => a.eval(s, v),
            Some(f) => graph::eval_node_ideal(
                s,
                s.math.nodes@,
                a.inp.dims,
                a.inp.scalar_bits,
                f,
                a.pos,
                a.locals,
                &v,
            ),
        }
    }

    pub open spec fn tensor(self, s: &OpSpec, b: u32) -> IdealTensor {
        match self.ideal {
            Some(f) => f(b),
            None => graph::decode_ideal_tensor(
                buffer_dtype_at(s, b as int),
                (self.arg.inp.tensors)(b),
            ),
        }
    }
}

pub proof fn at_coord(s: &OpSpec, e: Frame, v: ValueId, b: u32, idx: ValueId, q: Shape)
    requires
        node_at(s.math.nodes@, v) == Some(Expr::Read { buf: b, index: idx }),
        b < s.domain.buffers@.len(),
        access_at(s, b as int) == Some(Access::In),
        q.len() > 0,
        positive(buffer_shape(s, &e.arg.inp, b as int)),
        inside(buffer_shape(s, &e.arg.inp, b as int), q),
        e.tensor(s, b).defined,
        e.tensor(s, b).dims == buffer_shape(s, &e.arg.inp, b as int),
        e.eval(s, idx) == Value::Int(horner_flat(buffer_shape(s, &e.arg.inp, b as int), q)),
    ensures
        e.eval(s, v) == (e.tensor(s, b).at)(q),
{
    let sh = buffer_shape(s, &e.arg.inp, b as int);
    lemma_horner_coord(sh, q);
    match e.ideal {
        Some(_) => {},
        None => {
            let t = (e.arg.inp.tensors)(b);
            assert(t.get(q) == (t.at)(q));
        },
    }
}

pub proof fn apply(s: &OpSpec, e: Frame, v: ValueId, op: BinaryOp, l: ValueId, r: ValueId)
    requires
        node_at(s.math.nodes@, v) == Some(Expr::Binary { binary_op: op, lhs: l, rhs: r }),
        !(op is And) && !(op is Or),
    ensures
        e.eval(s, v) == eval_binary(op, e.eval(s, l), e.eval(s, r)),
{
    match e.ideal {
        Some(_) => {},
        None => binary(s, e.arg, v, op, l, r),
    }
}

pub open spec fn extend(e: Frame, a: Value, b: Value, n: i64) -> Value {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Value::Int(
            x * (if n == 0 {
                (e.arg.inp.dims)(0)
            } else {
                n as int
            }) + y,
        ),
        _ => Value::Invalid,
    }
}

/// One multiply and add in a Horner index. Zero denotes the symbolic stride.
pub(super) fn axis(s: &OpSpec, v: ValueId, n: i64) -> (out: Option<(ValueId, ValueId)>)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        out is Some ==> forall|e: Frame|
            {
                let a = e.eval(s, out->Some_0.0);
                let b = e.eval(s, out->Some_0.1);
                a is Int && b is Int ==> #[trigger] e.eval(s, v) == extend(e, a, b, n)
            },
{
    let ns = &s.math.nodes;
    let (m, b) = parse_sum(ns, v)?;
    let (a, u) = parse_product(ns, m)?;
    if n == 0 {
        if !matches!(node(ns,u),Some(Expr::Dim{id:0})) {
            return None;
        }
    } else if !matches!(node(ns,u),Some(Expr::IntLit{int_val}) if int_val==n) {
        return None;
    }
    proof {
        assert forall|e: Frame|
            {
                let l = e.eval(s, a);
                let r = e.eval(s, b);
                l is Int && r is Int
            } implies #[trigger] e.eval(s, v) == extend(e, e.eval(s, a), e.eval(s, b), n) by {
            apply(s, e, m, BinaryOp::Mul, a, u);
            apply(s, e, v, BinaryOp::Add, m, b);
            assert(e.eval(s, u) == Value::Int(
                if n == 0 {
                    (e.arg.inp.dims)(0)
                } else {
                    n as int
                },
            ));
        }
    }
    Some((a, b))
}

pub(super) fn read_node(s: &OpSpec, v: ValueId, b: u32) -> (idx: Option<ValueId>)
    requires
        graph_ordered(s.math.nodes@),
    ensures
        idx is Some ==> node_at(s.math.nodes@, v) == Some(
            Expr::Read { buf: b, index: idx->Some_0 },
        ),
{
    match node(&s.math.nodes, v)? {
        Expr::Read { buf, index } if buf == b => Some(index),
        _ => None,
    }
}

pub(super) fn coord_node(s: &OpSpec, v: ValueId, d: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
    ensures
        ok ==> forall|e: Frame|
            d < e.arg.pos.len() ==> #[trigger] e.eval(s, v) == Value::Int(e.arg.pos[d as int]),
{
    matches!(node(&s.math.nodes,v),Some(Expr::Coord{axis}) if axis==d)
}

pub(super) fn local(s: &OpSpec, v: ValueId, i: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
    ensures
        ok ==> node_at(s.math.nodes@, v) == Some(Expr::Local { depth: i }),
        ok ==> forall|e: Frame|
            i < e.arg.locals.len() ==> #[trigger] e.eval(s, v) == e.arg.locals[i as int],
{
    matches!(node(&s.math.nodes,v),Some(Expr::Local{depth}) if depth==i)
}

pub(super) fn integer(s: &OpSpec, v: ValueId, i: i64) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
    ensures
        ok ==> forall|e: Frame| #[trigger] e.eval(s, v) == Value::Int(i as int),
{
    matches!(node(&s.math.nodes,v),Some(Expr::IntLit{int_val}) if int_val==i)
}

} // verus!
