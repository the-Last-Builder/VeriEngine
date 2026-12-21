//! An ordered native inner product and its completed-real scaling. Only the
//! two factors are supplied at each index, in the actual nested fold frame.
use super::expr::*;
use super::expr_weighted::*;
use super::semantics::*;
use super::value::*;
use super::*;
use vstd::prelude::*;

verus! {

pub ghost struct Factors {
    pub left: spec_fn(int) -> real,
    pub right: spec_fn(int) -> real,
}

impl Factors {
    /// Two mathematical sums over [lo, end), independent of the evaluator.
    pub open spec fn prefix(self, lo: int, end: int) -> Number {
        let n = (end - lo) as nat;
        let term = |k: nat| (self.left)(lo + k) * (self.right)(lo + k);
        Number { x: partial(term, n), mag: partial(|k: nat| abs(term(k)), n), valid: true }
    }
}

pub ghost struct ProductSum {
    pub sum: Sum,
    pub lhs: ValueId,
    pub rhs: ValueId,
}

impl ProductSum {
    pub open spec fn leaves(self, e: Environment, xs: Factors, i: int, acc: Number) -> bool {
        let frame = seq![Value::Int(i), Value::Real(acc)] + e.locals;
        &&& e.at(frame, self.lhs) == Value::Real(exact((xs.left)(i)))
        &&& e.at(frame, self.rhs) == Value::Real(exact((xs.right)(i)))
    }

    pub open spec fn paired(self, e: Environment, xs: Factors, lo: int, hi: int) -> bool {
        &&& lo <= hi
        &&& self.sum.shape(e.nodes)
        &&& node_at(e.nodes, self.sum.term) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.lhs, rhs: self.rhs },
        )
        &&& forall|i: int, acc: Number|
            lo <= i < hi && value_valid(Value::Real(acc)) ==> #[trigger] self.leaves(e, xs, i, acc)
    }
}

} // verus!
pub mod indexed {
    //! Indexed row reads and inner-product factor bindings over `OpSpec` buffers.
    use super::super::expr::*;
    use super::super::expr_weighted::Environment;
    use super::super::semantics::*;
    use super::super::value::*;
    use super::super::*;
    use super::*;
    use crate::analysis::Cut;
    use vstd::prelude::*;

    verus! {

pub ghost struct Row {
    pub buffer: u32,
    pub length: u64,
    pub base: int,
}

impl Row {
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

    pub open spec fn bits(self, e: Environment, d: int) -> int {
        semantics::old_bits(&e.input, self.buffer as int, seq![self.base + d])
    }

    pub open spec fn decoded(self, e: Environment, d: int) -> real {
        buffer_dtype_at(&e.op, self.buffer as int).decode(self.bits(e, d))
    }

    pub open spec fn readable(self, e: Environment, width: int) -> bool {
        &&& self.vector(e)
        &&& 0 <= self.base && self.base + width <= self.length
        &&& forall|d: int|
            0 <= d < width ==> buffer_dtype_at(&e.op, self.buffer as int).finite(
                #[trigger] self.bits(e, d),
            )
    }
}

pub open spec fn factors(e: Environment, left: Row, right: Row) -> Factors {
    Factors { left: |d: int| left.decoded(e, d), right: |d: int| right.decoded(e, d) }
}

pub ghost struct RowRead {
    pub read: ValueId,
    pub coord: ValueId,
    pub index: ValueId,
    pub base: ValueId,
    pub feature: ValueId,
}

impl RowRead {
    pub open spec fn shape(self, nodes: Seq<Expr>, leaf: ValueId, row: Row) -> bool {
        &&& node_at(nodes, leaf) == Some(
            Expr::At { value: self.read, extent: row.length, index: self.index },
        )
        &&& node_at(nodes, self.read) == Some(Expr::Read { buf: row.buffer, index: self.coord })
        &&& node_at(nodes, self.coord) == Some(Expr::Coord { axis: 0 })
        &&& node_at(nodes, self.index) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.base, rhs: self.feature },
        )
        &&& node_at(nodes, self.feature) == Some(Expr::Local { depth: 0 })
    }

    /// Evaluate the offset in the consumer's frame, before At rebinds Coord.
    pub open spec fn base_at(self, e: Environment, row: Row, d: int, acc: Number) -> bool {
        let frame = seq![Value::Int(d), Value::Real(acc)] + e.locals;
        e.at(frame, self.base) == Value::Int(row.base)
    }

    pub open spec fn indexed(self, e: Environment, leaf: ValueId, row: Row, width: int) -> bool {
        &&& self.shape(e.nodes, leaf, row)
        &&& row.readable(e, width)
        &&& forall|d: int, acc: Number|
            0 <= d < width && value_valid(Value::Real(acc)) ==> #[trigger] self.base_at(
                e,
                row,
                d,
                acc,
            )
    }
}

pub ghost struct IndexedProduct {
    pub product: ProductSum,
    pub left: RowRead,
    pub right: RowRead,
}

impl IndexedProduct {
    pub open spec fn indexed(self, e: Environment, left: Row, right: Row, width: int) -> bool {
        let p = self.product;
        &&& width > 0
        &&& p.sum.shape(e.nodes)
        &&& node_at(e.nodes, p.sum.term) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: p.lhs, rhs: p.rhs },
        )
        &&& self.left.indexed(e, p.lhs, left, width)
        &&& self.right.indexed(e, p.rhs, right, width)
    }
}

} // verus!
}
