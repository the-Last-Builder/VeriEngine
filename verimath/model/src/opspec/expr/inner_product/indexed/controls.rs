//! The left row starts at Coord(0) * width. The right offset is captured
//! from the outer frame. Both inputs have repeated codes at the start.
use super::*;

verus! {

spec fn graph(buffer: u32) -> Seq<Expr> {
    seq![
        Expr::IntLit { int_val: 0 },
        Expr::IntLit { int_val: 2 },
        Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } },
        Expr::Coord { axis: 0 },
        Expr::Local { depth: 0 },
        Expr::Local { depth: 1 },
        Expr::Local { depth: 2 },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs: result(3), rhs: result(1) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(7), rhs: result(4) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(6), rhs: result(4) },
        Expr::Read { buf: 0, index: result(3) },
        Expr::Read { buf: buffer, index: result(3) },
        Expr::At { value: result(10), extent: 4, index: result(8) },
        Expr::At { value: result(11), extent: 4, index: result(9) },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs: result(12), rhs: result(13) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(5), rhs: result(14) },
        Expr::Fold { init: result(2), lo: result(0), hi: result(1), step: result(15) },
        Expr::Unary { unary_op: UnaryOp::ToReal, arg: result(1) },
        Expr::Unary { unary_op: UnaryOp::Sqrt, arg: result(17) },
        Expr::Binary { binary_op: BinaryOp::Div, lhs: result(16), rhs: result(18) },
    ]
}

spec fn indexed_product() -> IndexedProduct {
    IndexedProduct {
        product: ProductSum {
            sum: Sum { step: result(15), acc: result(5), term: result(14) },
            lhs: result(12),
            rhs: result(13),
        },
        left: RowRead {
            read: result(10),
            coord: result(3),
            index: result(8),
            base: result(7),
            feature: result(4),
        },
        right: RowRead {
            read: result(11),
            coord: result(3),
            index: result(9),
            base: result(6),
            feature: result(4),
        },
    }
}

spec fn row(buffer: u32, base: int) -> Row {
    Row { buffer, length: 4, base }
}

spec fn layout(s: &OpSpec) -> bool {
    &&& s.domain.buffers@.len() >= 2 && s.effects.access@.len() >= 2
    &&& s.domain.buffers@[0].shape@ == seq![Extent::Const { val: 4 }]
    &&& s.domain.buffers@[1].shape@ == seq![Extent::Const { val: 4 }]
    &&& s.domain.buffers@[0].dtype == Storage::Ue8m0
    &&& s.domain.buffers@[1].dtype == Storage::Ue8m0
    &&& s.effects.access@[0] == Access::In && s.effects.access@[1] == Access::In
}

spec fn env(s: &OpSpec, buffer: u32, base: int, code: int) -> Environment {
    let input = InputState {
        dims: |_: u32| 0int,
        scalar_bits: |_: u32| 0int,
        tensors: |b: u32|
            bit_tensor(
                seq![4int],
                true,
                |p: Shape|
                    if b == 0 && p[0] == 2 {
                        128int
                    } else if b == 1 && p[0] == 1 {
                        code
                    } else {
                        127int
                    },
            ),
    };
    Environment {
        op: *s,
        nodes: graph(buffer),
        input,
        coords: seq![1int],
        locals: seq![Value::Int(base)],
    }
}

proof fn vectors(s: &OpSpec, buffer: u32, base: int, code: int)
    requires
        layout(s),
    ensures
        ({
            let e = env(s, buffer, base, code);
            &&& row(0, 2).vector(e) && row(1, 0).vector(e)
            &&& row(1, 0).bits(e, 1) == code
        }),
        Storage::Ue8m0.finite(127) && Storage::Ue8m0.finite(128),
        Storage::Ue8m0.decode(127) == 1real && Storage::Ue8m0.decode(128) == 2real,
{
    let e = env(s, buffer, base, code);
    assert(semantics::buffer_shape(s, &e.input, 0) =~= seq![4int]);
    assert(semantics::buffer_shape(s, &e.input, 1) =~= seq![4int]);
    assert(positive(seq![4int]));
    assert(inside(seq![4int], seq![1int]));
    reveal(vstd::arithmetic::power::pow);
    assert(vstd::arithmetic::power2::pow2(8) == 256) by (compute);
    assert(vstd::arithmetic::power2::pow2(0) == 1) by (compute);
    assert(vstd::arithmetic::power2::pow2(1) == 2) by (compute);
}

proof fn indexed_rows(s: &OpSpec, buffer: u32, base: int)
    requires
        layout(s),
        buffer <= 1,
        0 <= base <= 1,
    ensures
        ({
            let e = env(s, buffer, base, 127);
            let left = row(0, 2);
            let right = row(buffer, base);
            &&& indexed_product().indexed(e, left, right, 2)
            &&& left.decoded(e, 0) == 2real && left.decoded(e, 1) == 1real
            &&& right.decoded(e, 0) == 1real
            &&& buffer == 1 ==> right.decoded(e, 1) == 1real
        }),
{
    vectors(s, buffer, base, 127);
    let e = env(s, buffer, base, 127);
    let a = indexed_product();
    let left = row(0, 2);
    let right = row(buffer, base);
    assert(buffer == 0 || buffer == 1);
    assert forall|d: int| 0 <= d < 2 implies Storage::Ue8m0.finite(#[trigger] left.bits(e, d)) by {
        assert(inside(seq![4int], seq![2 + d]));
    }
    assert forall|d: int| 0 <= d < 2 implies Storage::Ue8m0.finite(#[trigger] right.bits(e, d)) by {
        assert(inside(seq![4int], seq![base + d]));
    }
    assert(left.readable(e, 2));
    assert(right.readable(e, 2));
    assert forall|d: int, acc: Number|
        0 <= d < 2 && value_valid(Value::Real(acc)) implies #[trigger] a.left.base_at(
        e,
        left,
        d,
        acc,
    ) by {
        let f = seq![Value::Int(d), Value::Real(acc)] + e.locals;
        assert(e.at(f, result(3)) == Value::Int(1));
        assert(e.at(f, result(1)) == Value::Int(2));
    }
    assert forall|d: int, acc: Number|
        0 <= d < 2 && value_valid(Value::Real(acc)) implies #[trigger] a.right.base_at(
        e,
        right,
        d,
        acc,
    ) by {
        let f = seq![Value::Int(d), Value::Real(acc)] + e.locals;
        assert(f[2] == Value::Int(base));
    }
    assert(inside(seq![4int], seq![2int]));
    assert(inside(seq![4int], seq![3int]));
    assert(inside(seq![4int], seq![base]));
    assert(inside(seq![4int], seq![base + 1]));
}

proof fn two_products(xs: Factors)
    requires
        (xs.left)(0) == 2real && (xs.left)(1) == 1real,
        (xs.right)(0) == 1real && (xs.right)(1) == 1real,
    ensures
        xs.prefix(0, 2) == exact(3real),
{
    assert(xs.prefix(0, 0) == exact(0real));
    assert(xs.prefix(0, 1) == exact(2real));
}

proof fn scaled_rows(s: &OpSpec)
    requires
        layout(s),
{
    let e = env(s, 1, 0, 127);
    let a = indexed_product();
    let left = row(0, 2);
    let right = row(1, 0);
    indexed_rows(s, 1, 0);
    assert(e.at(e.locals, result(0)) == Value::Int(0));
    assert(e.at(e.locals, result(1)) == Value::Int(2));
    crate::lemma_dy_to_rat_def(CoreDy { m: 0, e: 0 });
    assert(e.at(e.locals, result(2)) == Value::Real(exact(0real)));
    lemma_indexed_score(
        e,
        a,
        left,
        right,
        2,
        result(16),
        result(1),
        result(17),
        result(18),
        result(19),
    );
    two_products(factors(e, left, right));
    assert(e.at(e.locals, result(16)) == Value::Real(exact(3real)));
    let v = e.at(e.locals, result(19));
    let scaled = Cut::point(3real).div(Cut::point(2real).sqrt());
    assert(denotes(v, scaled));
    assert(Quantity::read(v)->Some_0.mag == scaled);
}

proof fn shifted_coordinate(s: &OpSpec)
    requires
        layout(s),
{
    let e = env(s, 1, 1, 127);
    let a = indexed_product();
    let acc = exact(0real);
    let f = seq![Value::Int(0), Value::Real(acc)] + e.locals;
    indexed_rows(s, 1, 1);
    lemma_leaves(e, a, row(0, 2), row(1, 1), 2, 0, acc);
    assert(e.at(f, a.right.index) == Value::Int(1));
    assert(e.at(f, a.product.rhs) == Value::Real(exact(1real)));
    assert(inside(seq![4int], seq![0int]));
    assert(row(1, 0).bits(e, 0) == row(1, 1).bits(e, 0));
    assert(!a.right.base_at(e, row(1, 0), 0, acc));
    assert(!a.indexed(e, row(0, 2), row(1, 0), 2));
}

proof fn wrong_tensor(s: &OpSpec)
    requires
        layout(s),
{
    let e = env(s, 0, 0, 127);
    let a = indexed_product();
    let acc = exact(0real);
    let f = seq![Value::Int(0), Value::Real(acc)] + e.locals;
    indexed_rows(s, 0, 0);
    lemma_leaves(e, a, row(0, 2), row(0, 0), 2, 0, acc);
    assert(e.at(f, a.right.index) == Value::Int(0));
    assert(e.at(f, a.product.rhs) == Value::Real(exact(1real)));
    assert(inside(seq![4int], seq![0int]));
    assert(row(0, 0).bits(e, 0) == row(1, 0).bits(e, 0));
    assert(!a.right.shape(e.nodes, a.product.rhs, row(1, 0)));
    assert(!a.indexed(e, row(0, 2), row(1, 0), 2));
}

proof fn past_end(s: &OpSpec) {
    let e = env(s, 1, 3, 127);
    let a = indexed_product();
    let acc = exact(0real);
    let f = seq![Value::Int(1), Value::Real(acc)] + e.locals;
    assert(e.at(f, a.right.base) == Value::Int(3));
    assert(e.at(f, a.right.feature) == Value::Int(1));
    assert(e.at(f, a.right.index) == Value::Int(4));
    assert(e.at(f, a.product.rhs) == Value::Invalid);
    assert(e.at(f, a.product.sum.term) == Value::Invalid);
    assert(!a.indexed(e, row(0, 2), row(1, 3), 2));
}

proof fn invalid_code(s: &OpSpec)
    requires
        layout(s),
{
    let e = env(s, 1, 0, 255);
    let a = indexed_product();
    let right = row(1, 0);
    let acc = exact(0real);
    let f = seq![Value::Int(1), Value::Real(acc)] + e.locals;
    vectors(s, 1, 0, 255);
    assert(e.at(f, a.right.base) == Value::Int(0));
    lemma_read(e, a.right, a.product.rhs, right, 1, acc);
    assert(e.at(f, a.right.index) == Value::Int(1));
    assert(!Storage::Ue8m0.finite(right.bits(e, 1)));
    assert(e.at(f, a.product.rhs) == Value::Invalid);
    assert(e.at(f, a.product.sum.term) == Value::Invalid);
    assert(!a.indexed(e, row(0, 2), right, 2));
}

} // verus!
