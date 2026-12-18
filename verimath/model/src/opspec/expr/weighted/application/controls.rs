//! Producers 1 and 2 select zero and exp(0). Producer 3 also gives exp(0),
//! and the two old slots have equal bits. Neither collision authorizes a swap.
use super::*;
use crate::analysis::exponential::*;

verus! {

spec fn graph(wi: ValueId, vi: ValueId) -> Seq<Expr> {
    seq![
        Expr::IntLit { int_val: 0 },
        Expr::IntLit { int_val: 1 },
        Expr::IntLit { int_val: 2 },
        Expr::IntLit { int_val: 3 },
        Expr::Unary { unary_op: UnaryOp::ToReal, arg: result(0) },
        Expr::Local { depth: 0 },
        Expr::Local { depth: 1 },
        Expr::Coord { axis: 0 },
        Expr::Binary { binary_op: BinaryOp::Lt, lhs: result(7), rhs: result(2) },
        Expr::Unary { unary_op: UnaryOp::Exp, arg: result(4) },
        Expr::If { cond: result(8), then_expr: result(4), else_expr: result(9) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(1), rhs: result(5) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(5), rhs: result(1) },
        Expr::Binary { binary_op: BinaryOp::Sub, lhs: result(7), rhs: result(1) },
        Expr::At { value: result(13), extent: 4, index: result(11) },
        Expr::Read { buf: 0, index: result(7) },
        Expr::At { value: result(10), extent: 4, index: result(12) },
        Expr::At { value: result(10), extent: 4, index: wi },
        Expr::At { value: result(15), extent: 2, index: vi },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs: result(17), rhs: result(18) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(6), rhs: result(16) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(6), rhs: result(19) },
        Expr::Fold { init: result(4), lo: result(0), hi: result(2), step: result(20) },
        Expr::Fold { init: result(4), lo: result(0), hi: result(2), step: result(21) },
        Expr::Binary { binary_op: BinaryOp::Div, lhs: result(23), rhs: result(22) },
        Expr::Fold { init: result(4), lo: result(0), hi: result(1), step: result(20) },
        Expr::Fold { init: result(4), lo: result(0), hi: result(1), step: result(21) },
        Expr::Binary { binary_op: BinaryOp::Div, lhs: result(26), rhs: result(25) },
    ]
}

spec fn apps(wi: ValueId, vi: ValueId) -> Applications {
    Applications {
        sums: Sums {
            mass: Sum { step: result(20), acc: result(6), term: result(16) },
            numerator: Sum { step: result(21), acc: result(6), term: result(19) },
            weight: result(17),
            value: result(18),
        },
        mass_index: result(12),
        weight_index: wi,
        choice: result(10),
        mask: result(8),
        zero: result(4),
        exp: result(9),
        score: result(4),
        value_index: vi,
        read: result(15),
        coord: result(7),
    }
}

spec fn source() -> Sources {
    Sources { base: 1, extent: 4, buffer: 0, length: 2, position: |j: int| j - 1 }
}

spec fn samples() -> Samples {
    let z = Cut::point(0real);
    let one = Cut::point(1real);
    Samples { scores: seq![z, z], values: seq![one, one], active: seq![false, true] }
}

spec fn layout(s: &OpSpec) -> bool {
    &&& s.domain.buffers@.len() > 0
    &&& s.domain.buffers@[0].shape@ == seq![Extent::Const { val: 2 }]
    &&& s.domain.buffers@[0].dtype == Storage::Ue8m0
    &&& s.effects.access@.len() > 0 && s.effects.access@[0] == Access::In
}

spec fn env(s: &OpSpec, wi: ValueId, vi: ValueId) -> Environment {
    let input = InputState {
        dims: |_: u32| 0int,
        scalar_bits: |_: u32| 0int,
        tensors: |_: u32| bit_tensor(seq![2int], true, |_: Shape| 127int),
    };
    Environment { op: *s, nodes: graph(wi, vi), input, coords: seq![9int], locals: seq![] }
}

proof fn slots(s: &OpSpec, wi: ValueId, vi: ValueId)
    requires
        layout(s),
    ensures
        source().vector(env(s, wi, vi)),
        forall|k: int|
            0 <= k < 2 ==> #[trigger] source().slot(env(s, wi, vi), k, Cut::point(1real)),
{
    let e = env(s, wi, vi);
    assert(semantics::buffer_shape(s, &e.input, 0) =~= seq![2int]);
    assert(positive(seq![2int]));
    reveal(vstd::arithmetic::power::pow);
    assert(vstd::arithmetic::power2::pow2(8) == 256) by (compute);
    assert(vstd::arithmetic::power2::pow2(0) == 1) by (compute);
    assert(Storage::Ue8m0.finite(127));
    assert(Storage::Ue8m0.decode(127) == 1real);
    assert forall|k: int| 0 <= k < 2 implies #[trigger] source().slot(e, k, Cut::point(1real)) by {
        assert(inside(seq![2int], seq![k]));
    }
}

proof fn producer(e: Environment, wi: ValueId, vi: ValueId, frame: Seq<Value>, j: int)
    requires
        e.nodes == graph(wi, vi),
    ensures
        ({
            let p = Environment { coords: seq![j], ..e };
            &&& p.at(frame, result(8)) == Value::Bool(j < 2)
            &&& p.at(frame, result(4)) == Value::Real(exact(0real))
            &&& p.at(frame, result(10)) == Value::Real(
                exact(
                    if j < 2 {
                        0real
                    } else {
                        1real
                    },
                ),
            )
            &&& p.at(frame, result(13)) == Value::Int(j - 1)
        }),
{
    let p = Environment { coords: seq![j], ..e };
    assert(p.at(frame, result(0)) == Value::Int(0));
    assert(p.at(frame, result(1)) == Value::Int(1));
    assert(p.at(frame, result(2)) == Value::Int(2));
    assert(p.at(frame, result(4)) == Value::Real(exact(0real)));
    assert(p.at(frame, result(7)) == Value::Int(j));
    assert(p.at(frame, result(8)) == Value::Bool(j < 2));
    lemma_exp_zero();
    quantity::lemma_points(1real, 1real);
    assert(p.at(frame, result(9)) == Value::Real(exact(1real)));
}

proof fn step_operands(s: &OpSpec, i: int, acc: Value)
    requires
        0 <= i < 2,
    ensures
        apps(result(11), result(14)).operands(
            env(s, result(11), result(14)),
            source(),
            samples(),
            i,
            acc,
        ),
{
    let e = env(s, result(11), result(14));
    let frame = seq![Value::Int(i), acc] + e.locals;
    assert(i == 0 || i == 1);
    assert(e.at(frame, result(1)) == Value::Int(1));
    assert(e.at(frame, result(5)) == Value::Int(i));
    assert(e.at(frame, result(11)) == Value::Int(1 + i));
    assert(e.at(frame, result(12)) == Value::Int(1 + i));
    producer(e, result(11), result(14), frame, 1 + i);
    assert(e.at(frame, result(14)) == Value::Int(i));
    lemma_point(0real);
    quotient::lemma_abs_point(0real);
}

proof fn indexed(s: &OpSpec)
    requires
        layout(s),
    ensures
        apps(result(11), result(14)).indexed(
            env(s, result(11), result(14)),
            source(),
            samples(),
            0,
            2,
        ),
{
    let e = env(s, result(11), result(14));
    let a = apps(result(11), result(14));
    let src = source();
    let xs = samples();
    slots(s, result(11), result(14));
    lemma_point(0real);
    lemma_point(1real);
    assert forall|i: int|
        0 <= i < xs.active.len() && #[trigger] xs.active[i] implies xs.scores[i].wf()
        && xs.values[i].wf() by {
        assert(i == 1);
    }
    assert forall|i: int| 0 <= i < 2 implies {
        &&& 0 <= src.base + i < src.extent
        &&& #[trigger] src.slot(e, (src.position)(src.base + i), xs.values[i])
    } by {
        assert(i == 0 || i == 1);
        assert(src.slot(e, i, Cut::point(1real)));
    }
    assert forall|i: int, acc: Value| 0 <= i < 2 && value_valid(acc) implies #[trigger] a.operands(
        e,
        src,
        xs,
        i,
        acc,
    ) by {
        step_operands(s, i, acc);
    }
}

proof fn indexed_folds(s: &OpSpec)
    requires
        layout(s),
{
    let e = env(s, result(11), result(14));
    let a = apps(result(11), result(14));
    let src = source();
    let xs = samples();
    indexed(s);
    lemma_point(0real);
    assert(e.at(e.locals, result(0)) == Value::Int(0));
    assert(e.at(e.locals, result(1)) == Value::Int(1));
    assert(e.at(e.locals, result(2)) == Value::Int(2));
    assert(e.at(e.locals, result(4)) == Value::Real(exact(0real)));
    let z = Cut::point(0real);
    lemma_indexed_quotient(e, a, src, xs, 0, 1, result(25), result(26), result(27), z);
    assert(!xs.has_active(0, 1));
    assert(e.at(e.locals, result(27)) == Value::Invalid);
    lemma_indexed_quotient(e, a, src, xs, 0, 2, result(22), result(23), result(24), z);
    assert(xs.active[1]);
    assert(xs.has_active(0, 2));
    assert(value_valid(e.at(e.locals, result(24))));
}

proof fn same_weight_wrong_producer(s: &OpSpec) {
    let e = env(s, result(3), result(14));
    let a = apps(result(3), result(14));
    let acc = Value::Real(exact(0real));
    let frame = seq![Value::Int(1), acc] + e.locals;
    assert(a.shape(e.nodes, source()));
    assert(e.at(frame, result(1)) == Value::Int(1));
    assert(e.at(frame, result(5)) == Value::Int(1));
    assert(e.at(frame, a.mass_index) == Value::Int(2));
    assert(e.at(frame, a.weight_index) == Value::Int(3));
    producer(e, result(3), result(14), frame, 2);
    producer(e, result(3), result(14), frame, 3);
    assert(e.at(frame, a.sums.mass.term) == Value::Real(exact(1real)));
    assert(e.at(frame, a.sums.weight) == Value::Real(exact(1real)));
    assert(!a.operands(e, source(), samples(), 1, acc));
    assert(!a.indexed(e, source(), samples(), 0, 2));
}

proof fn same_value_wrong_key(s: &OpSpec)
    requires
        layout(s),
{
    let e = env(s, result(11), result(0));
    let a = apps(result(11), result(0));
    let acc = Value::Real(exact(0real));
    let frame = seq![Value::Int(1), acc] + e.locals;
    slots(s, result(11), result(0));
    assert(a.shape(e.nodes, source()));
    assert(e.at(frame, a.value_index) == Value::Int(0));
    assert((source().position)(2) == 1);
    assert(source().slot(e, 1, samples().values[1]));
    value_at(e, a, source(), frame, 0, Cut::point(1real));
    assert(denotes(e.at(frame, a.sums.value), samples().values[1]));
    assert(!a.operands(e, source(), samples(), 1, acc));
    assert(!a.indexed(e, source(), samples(), 0, 2));
}

proof fn strict_masked_value(s: &OpSpec) {
    let e = env(s, result(11), result(2));
    let a = apps(result(11), result(2));
    let acc = Value::Real(exact(0real));
    let frame = seq![Value::Int(0), acc] + e.locals;
    assert(a.shape(e.nodes, source()));
    assert(e.at(frame, result(1)) == Value::Int(1));
    assert(e.at(frame, result(5)) == Value::Int(0));
    assert(e.at(frame, a.weight_index) == Value::Int(1));
    producer(e, result(11), result(2), frame, 1);
    assert(e.at(frame, a.sums.weight) == Value::Real(exact(0real)));
    assert(e.at(frame, a.value_index) == Value::Int(2));
    assert(e.at(frame, a.sums.value) == Value::Invalid);
    assert(e.at(frame, a.sums.numerator.term) == Value::Invalid);
    assert(!a.sums.leaves(e, samples(), 0, acc));
    assert(!a.sums.paired(e, samples(), 0, 2));
}

} // verus!
