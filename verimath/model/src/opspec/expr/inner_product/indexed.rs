//! Contiguous rows in the original inputs. A row's identity and offset are
//! independent of the expression nodes that must produce its coordinates.
use super::*;

mod controls;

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

/// An in-bounds read still has to decode successfully. Keep that distinction
/// visible even when the selected code is not finite.
pub proof fn lemma_read(e: Environment, a: RowRead, leaf: ValueId, row: Row, d: int, acc: Number)
    requires
        a.shape(e.nodes, leaf, row),
        row.vector(e),
        0 <= row.base + d < row.length,
        a.base_at(e, row, d, acc),
    ensures
        ({
            let frame = seq![Value::Int(d), Value::Real(acc)] + e.locals;
            let dtype = buffer_dtype_at(&e.op, row.buffer as int);
            &&& e.at(frame, a.index) == Value::Int(row.base + d)
            &&& e.at(frame, leaf) == decode_bits_value(dtype, row.bits(e, d))
            &&& dtype.finite(row.bits(e, d)) ==> e.at(frame, leaf) == Value::Real(
                exact(row.decoded(e, d)),
            )
        }),
{
    let frame = seq![Value::Int(d), Value::Real(acc)] + e.locals;
    let k = row.base + d;
    assert(e.at(frame, a.feature) == Value::Int(d));
    assert(e.at(frame, a.index) == Value::Int(k));
    let b = row.buffer as int;
    let sh = semantics::buffer_shape(&e.op, &e.input, b);
    let p = seq![k];
    assert(positive(sh) && inside(sh, p));
    assert(size(sh.skip(1)) == 1);
    assert(size(sh) == row.length);
    vstd::arithmetic::div_mod::lemma_small_mod(k as nat, row.length as nat);
    assert(coord(sh, k)[0] == k);
    assert(coord(sh, k) =~= p);
    let reader = Environment { coords: p, ..e };
    assert(reader.at(frame, a.coord) == Value::Int(k));
    assert(reader.at(frame, a.read) == decode_bits_value(
        buffer_dtype_at(&e.op, b),
        row.bits(e, d),
    ));
    assert(e.at(frame, leaf) == reader.at(frame, a.read));
}

pub proof fn lemma_leaves(
    e: Environment,
    a: IndexedProduct,
    left: Row,
    right: Row,
    width: int,
    d: int,
    acc: Number,
)
    requires
        a.indexed(e, left, right, width),
        0 <= d < width,
        value_valid(Value::Real(acc)),
    ensures
        a.product.leaves(e, factors(e, left, right), d, acc),
        ({
            let frame = seq![Value::Int(d), Value::Real(acc)] + e.locals;
            &&& e.at(frame, a.left.index) == Value::Int(left.base + d)
            &&& e.at(frame, a.right.index) == Value::Int(right.base + d)
        }),
{
    lemma_read(e, a.left, a.product.lhs, left, d, acc);
    lemma_read(e, a.right, a.product.rhs, right, d, acc);
}

pub proof fn lemma_paired(e: Environment, a: IndexedProduct, left: Row, right: Row, width: int)
    requires
        a.indexed(e, left, right, width),
    ensures
        a.product.paired(e, factors(e, left, right), 0, width),
{
    let xs = factors(e, left, right);
    assert forall|d: int, acc: Number|
        0 <= d < width && value_valid(Value::Real(acc)) implies #[trigger] a.product.leaves(
        e,
        xs,
        d,
        acc,
    ) by {
        lemma_leaves(e, a, left, right, width, d, acc);
    }
}

/// The same width bounds both feature coordinates, the fold and the scale.
pub proof fn lemma_indexed_score(
    e: Environment,
    a: IndexedProduct,
    left: Row,
    right: Row,
    width: int,
    fold: ValueId,
    width_id: ValueId,
    dimension: ValueId,
    divisor: ValueId,
    score: ValueId,
)
    requires
        a.indexed(e, left, right, width),
        e.seeded(fold, a.product.sum.step, 0, width),
        e.at(e.locals, width_id) == Value::Int(width),
        node_at(e.nodes, dimension) == Some(
            Expr::Unary { unary_op: UnaryOp::ToReal, arg: width_id },
        ),
        node_at(e.nodes, divisor) == Some(Expr::Unary { unary_op: UnaryOp::Sqrt, arg: dimension }),
        node_at(e.nodes, score) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: fold, rhs: divisor },
        ),
    ensures
        a.product.paired(e, factors(e, left, right), 0, width),
        ({
            let dot = factors(e, left, right).prefix(0, width);
            let r = Cut::point(width as real).sqrt();
            let v = e.at(e.locals, score);
            &&& e.at(e.locals, fold) == Value::Real(dot) && value_valid(Value::Real(dot))
            &&& denotes(e.at(e.locals, divisor), r) && r.above(0real)
            &&& denotes(v, Cut::point(dot.x).div(r))
            &&& Quantity::read(v)->Some_0.mag == Cut::point(dot.mag).div(r)
        }),
{
    lemma_paired(e, a, left, right, width);
    lemma_scaled_score(
        e,
        a.product,
        factors(e, left, right),
        0,
        width,
        fold,
        width,
        width_id,
        dimension,
        divisor,
        score,
    );
}

} // verus!
