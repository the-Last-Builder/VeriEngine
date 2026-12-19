//! Exercise the dependency graph of both sums, including the shared key
//! expression below the score and the separate application in the V index.
use super::*;

verus! {

spec fn row(time: i64, groups: int, output: int) -> Row {
    Row { heads: 4, groups, per_group: (4int / groups) as i64, time, width: 128, output }
}

spec fn op(binary_op: BinaryOp, lhs: u32, rhs: u32) -> Expr {
    Expr::Binary { binary_op, lhs: result(lhs), rhs: result(rhs) }
}

spec fn graph(r: Row, divisor: i64, component: u32) -> Seq<Expr> {
    let src = r.sources(2);
    seq![
        Expr::Coord { axis: 0 },
        Expr::IntLit { int_val: r.time },
        Expr::IntLit { int_val: r.width },
        Expr::IntLit { int_val: divisor },
        op(BinaryOp::FloorDiv, 0, 1),
        op(BinaryOp::Mod, 4, 1),
        op(BinaryOp::Mod, 0, 1),
        op(BinaryOp::FloorDiv, 4, 1),
        op(BinaryOp::FloorDiv, 7, 3),
        op(BinaryOp::Mul, 8, 1),
        op(BinaryOp::Add, 9, 6),
        op(BinaryOp::Mul, 4, 2),
        op(BinaryOp::Mul, 10, 2),
        op(BinaryOp::Lt, 5, 6),
        Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } },
        Expr::IntLit { int_val: 0 },
        Expr::Local { depth: 0 },
        Expr::Local { depth: 1 },
        Expr::Read { buf: 0, index: result(0) },
        Expr::Read { buf: 1, index: result(0) },
        Expr::Read { buf: 2, index: result(0) },
        op(BinaryOp::Add, 11, 16),
        op(BinaryOp::Add, 12, 16),
        Expr::At {
            value: result(18),
            extent: (r.heads * r.time * r.width) as u64,
            index: result(21),
        },
        Expr::At { value: result(19), extent: src.length, index: result(22) },
        op(BinaryOp::Mul, 23, 24),
        op(BinaryOp::Add, 17, 25),
        Expr::Fold { init: result(14), lo: result(15), hi: result(2), step: result(26) },
        Expr::Unary { unary_op: UnaryOp::ToReal, arg: result(2) },
        Expr::Unary { unary_op: UnaryOp::Sqrt, arg: result(28) },
        op(BinaryOp::Div, 27, 29),
        Expr::Unary { unary_op: UnaryOp::Exp, arg: result(30) },
        Expr::If { cond: result(13), then_expr: result(14), else_expr: result(31) },
        Expr::Coord { axis: 0 },
        Expr::IntLit { int_val: r.width },
        Expr::IntLit { int_val: r.time },
        op(BinaryOp::FloorDiv, 33, 34),
        op(BinaryOp::Mul, 36, 35),
        op(BinaryOp::Mod, 33, 34),
        Expr::Local { depth: 0 },
        Expr::Local { depth: 0 },
        op(BinaryOp::Add, 37, 39),
        op(BinaryOp::Add, 37, 40),
        Expr::At { value: result(10), extent: src.extent, index: result(41) },
        op(BinaryOp::Mul, 43, 34),
        op(BinaryOp::Add, 44, component),
        Expr::At { value: result(20), extent: src.length, index: result(45) },
        Expr::At { value: result(32), extent: src.extent, index: result(41) },
        op(BinaryOp::Mul, 47, 46),
        op(BinaryOp::Add, 17, 48),
        Expr::At { value: result(32), extent: src.extent, index: result(42) },
        op(BinaryOp::Add, 17, 50),
        Expr::Fold { init: result(14), lo: result(15), hi: result(35), step: result(49) },
        Expr::Fold { init: result(14), lo: result(15), hi: result(35), step: result(51) },
        op(BinaryOp::Div, 52, 53),
    ]
}

spec fn ids() -> Indices {
    Indices {
        pair: result(0),
        time: result(1),
        per_group: result(3),
        query: result(4),
        i: result(5),
        j: result(6),
        head: result(7),
        group: result(8),
        group_base: result(9),
        key: result(10),
        feature_width: result(2),
        query_base: result(11),
        key_base: result(12),
        output: result(33),
        width: result(34),
        stride: result(35),
        row: result(36),
        first: result(37),
        component: result(38),
        weight_local: result(39),
        mass_local: result(40),
        key_at: result(43),
        value_base: result(44),
    }
}

spec fn apps() -> Applications {
    Applications {
        sums: Sums {
            mass: Sum { step: result(51), acc: result(17), term: result(50) },
            numerator: Sum { step: result(49), acc: result(17), term: result(48) },
            weight: result(47),
            value: result(46),
        },
        mass_index: result(42),
        weight_index: result(41),
        choice: result(32),
        mask: result(13),
        zero: result(14),
        exp: result(31),
        score: result(30),
        value_index: result(45),
        read: result(20),
        coord: result(0),
    }
}

spec fn env(e: Environment, r: Row) -> Environment {
    Environment { nodes: graph(r, r.per_group, 38), coords: seq![r.output], ..e }
}

spec fn scores(r: Row) -> Seq<Cut> {
    Seq::new(r.time as nat, |_: int| Cut::point(0real))
}

proof fn graph_shape(r: Row)
    ensures
        ids().shape(graph(r, r.per_group, 38), r, apps(), 2),
{
}

proof fn reference(e: Environment, t: i64, groups: int, output: int, j: int, acc: Value)
    requires
        t == 128 || t == 384,
        groups == 1 || groups == 2,
        0 <= output < 4 * t * 128,
        0 <= j < t,
    ensures
        ({
            let r = row(t, groups, output);
            let x = env(e, r);
            let frame = seq![Value::Int(j), acc] + e.locals;
            let p = Environment { coords: seq![r.first() + j], ..x };
            let group = (output / 128 / t as int) / (4int / groups);
            &&& r.legal()
            &&& p.at(frame, result(13)) == Value::Bool(output / 128 % (t as int) < j)
            &&& p.at(frame, result(8)) == Value::Int(group)
            &&& p.at(frame, result(11)) == Value::Int(output / 128 * 128)
            &&& p.at(frame, result(12)) == Value::Int((group * t + j) * 128)
            &&& x.at(frame, result(41)) == Value::Int(output / 128 * t + j)
            &&& x.at(frame, result(42)) == Value::Int(output / 128 * t + j)
            &&& x.at(frame, result(45)) == Value::Int((group * t + j) * 128 + output % 128)
            &&& r.i() < j ==> apps().operands(x, r.sources(2), r.samples(x, 2, scores(r)), j, acc)
        }),
{
    hide(eval_node);
    hide(graph);
    let r = row(t, groups, output);
    let x = env(e, r);
    let g = if groups == 1 {
        4int
    } else {
        2int
    };
    assert(groups * g == 4 && g * groups == 4) by (nonlinear_arith)
        requires
            (groups == 1 && g == 4) || (groups == 2 && g == 2),
    ;
    lemma_fundamental_div_mod_converse(4, groups, g, 0);
    assert(r.per_group == g);
    let h = r.heads;
    let s = r.time as int;
    let w = r.width as int;
    assert(h * s * w == 4 * s * 128 && h * s * w <= u64::MAX && h * s * s <= u64::MAX && groups * s
        * w <= u64::MAX) by (nonlinear_arith)
        requires
            h == 4,
            w == 128,
            0 < s <= 384,
            0 < groups <= 2,
    ;
    assert(r.legal());
    graph_shape(r);
    lemma_coordinates(x, r, apps(), ids(), 2, scores(r), j, acc);
    lemma_producer(x, r, apps(), ids(), 2, j, seq![Value::Int(j), acc] + e.locals);
}

proof fn endpoints(e: Environment, acc: Value) {
    hide(eval_node);
    hide(graph);
    reference(e, 128, 1, 0, 0, acc);
    let first = env(e, row(128, 1, 0));
    assert(first.at(seq![Value::Int(0), acc] + e.locals, result(13)) == Value::Bool(false));
    reference(e, 384, 1, 0, 1, acc);
    let r = row(384, 1, 0);
    let next = env(e, r);
    assert(apps().operands(next, r.sources(2), r.samples(next, 2, scores(r)), 1, acc));
    reference(e, 128, 2, 32785, 1, acc);
    let x = env(e, row(128, 2, 32785));
    assert(x.at(seq![Value::Int(1), acc] + e.locals, result(45)) == Value::Int(16529));
    reference(e, 384, 2, 196607, 383, acc);
    let last = env(e, row(384, 2, 196607));
    let diagonal = Environment { coords: seq![589823int], ..last };
    let frame = seq![Value::Int(383), acc] + e.locals;
    assert(diagonal.at(frame, result(13)) == Value::Bool(false));
    assert(last.at(frame, result(45)) == Value::Int(98303));
}

// Both mistakes are in bounds even at a masked producer. Neither an equal
// decoded value nor an absent score can justify changing that read.
proof fn wrong_positions(e: Environment) {
    hide(eval_node);
    let r = row(128, 2, 32785);
    let src = r.sources(2);
    let x = env(e, r);
    let xs = r.samples(x, 2, scores(r));
    let acc = Value::Real(exact(0real));
    reference(e, 128, 2, 32785, 1, acc);
    assert(apps().operands(x, src, xs, 1, acc));
    let wrong_group = Sources { position: |p: int| (p - src.base) * 128 + 17, ..src };
    let wrong_component = Sources { position: |p: int| (128 + p - src.base) * 128, ..src };
    assert((wrong_group.position)(src.base + 1) == 145 < src.length);
    assert((wrong_component.position)(src.base + 1) == 16512 < src.length);
    assert(!apps().operands(x, wrong_group, xs, 1, acc));
    assert(!apps().operands(x, wrong_component, xs, 1, acc));
    assert(!ids().shape(graph(r, 4, 38), r, apps(), 2));
    assert(!ids().shape(graph(r, 2, 15), r, apps(), 2));
}

} // verus!
