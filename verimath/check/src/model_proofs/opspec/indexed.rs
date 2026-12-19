//! Proof laws for indexed inner-product expression graphs over tensor buffers.
use super::application::*;
use super::inner_product::*;
use crate::model_proofs::opspec::inner_product as inner_product_proofs;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::inner_product::indexed::*;
use verimath_model::opspec::expr::weighted::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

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
    inner_product_proofs::lemma_scaled_score(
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
