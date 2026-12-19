//! Two zero-seeded sums in the expression evaluator. Link the leaves of the
//! steps, not their results: the two accumulators generally differ, even when
//! the weight has a single shared node. Only the ideal quotient is shift invariant.
use super::expr::*;
use super::semantics::*;
use super::value::*;
use super::value_quantity::*;
use super::*;
use crate::analysis::exponential::weighted::*;
use crate::analysis::*;
use vstd::prelude::*;

verus! {

pub ghost struct Environment {
    pub op: OpSpec,
    pub nodes: Seq<Expr>,
    pub input: InputState,
    pub coords: Seq<int>,
    pub locals: Seq<Value>,
}

impl Environment {
    pub open spec fn at(self, frame: Seq<Value>, id: ValueId) -> Value {
        eval_node(&self.op, self.nodes, &self.input, self.coords, frame, &id)
    }

    pub open spec fn steps(self, step: ValueId, i: int, hi: int, acc: Value) -> Value {
        eval_steps(
            &self.op,
            self.nodes,
            &self.input,
            self.coords,
            self.locals,
            None,
            step,
            i,
            hi,
            acc,
        )
    }

    pub open spec fn seeded(self, id: ValueId, step: ValueId, lo: int, hi: int) -> bool {
        match node_at(self.nodes, id) {
            Some(Expr::Fold { init, lo: l, hi: h, step: body }) => {
                &&& body == step
                &&& self.at(self.locals, init) == Value::Real(exact(0real))
                &&& self.at(self.locals, l) == Value::Int(lo)
                &&& self.at(self.locals, h) == Value::Int(hi)
            },
            _ => false,
        }
    }
}

/// A real with a valid cancellation-free scale, in either representation.
pub open spec fn denotes(v: Value, x: Cut) -> bool {
    let q = Quantity::read(v);
    &&& value_valid(v)
    &&& q is Some
    &&& q->Some_0.valid()
    &&& q->Some_0.x == x
}

pub ghost struct Sum {
    pub step: ValueId,
    pub acc: ValueId,
    pub term: ValueId,
}

impl Sum {
    pub open spec fn shape(self, nodes: Seq<Expr>) -> bool {
        &&& node_at(nodes, self.acc) == Some(Expr::Local { depth: 1 })
        &&& node_at(nodes, self.step) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.acc, rhs: self.term },
        )
    }
}

pub ghost struct Sums {
    pub mass: Sum,
    pub numerator: Sum,
    pub weight: ValueId,
    pub value: ValueId,
}

impl Sums {
    pub open spec fn shape(self, nodes: Seq<Expr>) -> bool {
        &&& self.mass.shape(nodes)
        &&& self.numerator.shape(nodes)
        &&& node_at(nodes, self.numerator.term) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.weight, rhs: self.value },
        )
    }

    /// The mass and product may use distinct applications of the same weight.
    /// Multiplication is strict, so even masked values must be defined.
    pub open spec fn leaves(self, e: Environment, xs: Samples, i: int, acc: Value) -> bool {
        let frame = seq![Value::Int(i), acc] + e.locals;
        let w = Quantity::exact(xs.term(i, Cut::point(0real)).mass);
        &&& Quantity::read(e.at(frame, self.mass.term)) == Some(w)
        &&& Quantity::read(e.at(frame, self.weight)) == Some(w)
        &&& denotes(e.at(frame, self.value), xs.values[i])
    }

    pub open spec fn paired(self, e: Environment, xs: Samples, lo: int, hi: int) -> bool {
        &&& self.shape(e.nodes)
        &&& xs.wf()
        &&& 0 <= lo <= hi <= xs.active.len()
        &&& forall|i: int, acc: Value|
            lo <= i < hi && value_valid(acc) ==> #[trigger] self.leaves(e, xs, i, acc)
    }
}

} // verus!
pub mod application {
    //! Indexed value-source applications for shifted-exponential weighted sums.
    use super::super::expr::*;
    use super::super::semantics::*;
    use super::super::value::*;
    use super::super::*;
    use super::*;
    use crate::analysis::exponential::weighted::*;
    use crate::analysis::Cut;
    use vstd::prelude::*;

    pub use super::super::expr_weighted_grouped as grouped;

    verus! {

/// Sample i comes from producer base + i. The caller supplies the intended
/// flat value position for that producer, including any grouping and component.
pub ghost struct Sources {
    pub base: int,
    pub extent: u64,
    pub buffer: u32,
    pub length: u64,
    pub position: spec_fn(int) -> int,
}

impl Sources {
    pub open spec fn vector(self, e: Environment) -> bool {
        let b = self.buffer as int;
        let tensor = (e.input.tensors)(self.buffer);
        &&& b < e.op.domain.buffers@.len()
        &&& readable_buffer(&e.op, b)
        &&& !buffer_dtype_at(&e.op, b).integer()
        &&& self.length > 0
        &&& semantics::buffer_shape(&e.op, &e.input, b) == seq![self.length as int]
        &&& tensor.defined && tensor.dims == seq![self.length as int]
    }

    pub open spec fn slot(self, e: Environment, k: int, x: Cut) -> bool {
        let b = self.buffer as int;
        let dtype = buffer_dtype_at(&e.op, b);
        let bits = semantics::old_bits(&e.input, b, seq![k]);
        &&& 0 <= k < self.length
        &&& dtype.finite(bits)
        &&& x == Cut::point(dtype.decode(bits))
    }
}

/// Only the producer is shared. Neither the At nodes nor their index
/// expressions need to have the same ID in the two steps.
pub ghost struct Applications {
    pub sums: Sums,
    pub mass_index: ValueId,
    pub weight_index: ValueId,
    pub choice: ValueId,
    pub mask: ValueId,
    pub zero: ValueId,
    pub exp: ValueId,
    pub score: ValueId,
    pub value_index: ValueId,
    pub read: ValueId,
    pub coord: ValueId,
}

impl Applications {
    pub open spec fn shape(self, nodes: Seq<Expr>, src: Sources) -> bool {
        &&& self.sums.shape(nodes)
        &&& node_at(nodes, self.sums.mass.term) == Some(
            Expr::At { value: self.choice, extent: src.extent, index: self.mass_index },
        )
        &&& node_at(nodes, self.sums.weight) == Some(
            Expr::At { value: self.choice, extent: src.extent, index: self.weight_index },
        )
        &&& node_at(nodes, self.choice) == Some(
            Expr::If { cond: self.mask, then_expr: self.zero, else_expr: self.exp },
        )
        &&& node_at(nodes, self.exp) == Some(
            Expr::Unary { unary_op: UnaryOp::Exp, arg: self.score },
        )
        &&& node_at(nodes, self.sums.value) == Some(
            Expr::At { value: self.read, extent: src.length, index: self.value_index },
        )
        &&& node_at(nodes, self.read) == Some(Expr::Read { buf: src.buffer, index: self.coord })
        &&& node_at(nodes, self.coord) == Some(Expr::Coord { axis: 0 })
    }

    pub open spec fn operands(
        self,
        e: Environment,
        src: Sources,
        xs: Samples,
        i: int,
        acc: Value,
    ) -> bool {
        let frame = seq![Value::Int(i), acc] + e.locals;
        let j = src.base + i;
        let producer = Environment { coords: seq![j], ..e };
        &&& e.at(frame, self.mass_index) == Value::Int(j)
        &&& e.at(frame, self.weight_index) == Value::Int(j)
        &&& producer.at(frame, self.mask) == Value::Bool(!xs.active[i])
        &&& !xs.active[i] ==> producer.at(frame, self.zero) == Value::Real(exact(0real))
        &&& xs.active[i] ==> denotes(producer.at(frame, self.score), xs.scores[i])
        &&& e.at(frame, self.value_index) == Value::Int((src.position)(j))
    }

    pub open spec fn indexed(
        self,
        e: Environment,
        src: Sources,
        xs: Samples,
        lo: int,
        hi: int,
    ) -> bool {
        &&& self.shape(e.nodes, src)
        &&& src.vector(e)
        &&& xs.wf()
        &&& 0 <= lo <= hi <= xs.active.len()
        &&& forall|i: int|
            lo <= i < hi ==> {
                &&& 0 <= src.base + i < src.extent
                &&& #[trigger] src.slot(e, (src.position)(src.base + i), xs.values[i])
            }
        &&& forall|i: int, acc: Value|
            lo <= i < hi && value_valid(acc) ==> #[trigger] self.operands(e, src, xs, i, acc)
    }
}

} // verus!
}
