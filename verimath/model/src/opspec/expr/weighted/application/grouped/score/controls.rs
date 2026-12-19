//! In-range alternatives still have to be the intended head, scale and
//! value slot. These controls use the same operand checks as the proof.
use super::*;

verus! {

proof fn swapped_head(e: Environment, r: Row, b: Inputs, g: Graph, j: int, other: int)
    requires
        r.legal(),
        g.producer(e.nodes, r, b),
        input(e, b.q, r.heads * r.time * r.width),
        input(e, b.k, r.groups * r.time * r.width),
        0 <= j <= r.i(),
        0 <= other < r.groups,
        other != r.group(),
{
    hide(eval_node);
    lemma_domains(r, 0, 0);
    let frame = seq![Value::Int(j), Value::Real(exact(0real))] + e.locals;
    lemma_score(e, r, b, g, j, frame);
    let p = Environment { coords: seq![r.first() + j], locals: frame, ..e };
    let t = r.time as int;
    let w = r.width as int;
    let row = other * t + j;
    let wrong = indexed::Row { base: row * w, ..b.key(r, j) };
    join(other, j, r.groups, t);
    join(row, 0, r.groups * t, w);
    join(row, w - 1, r.groups * t, w);
    readable(p, wrong, w);
    lemma_domains(r, j, 0);
    join(r.key(j), 0, r.groups * t, w);
    assert(wrong.base != b.key(r, j).base);
    let acc = exact(0real);
    assert(g.product.right.base_at(p, b.key(r, j), 0, acc));
    assert(!g.product.right.base_at(p, wrong, 0, acc));
    assert(!g.product.indexed(p, b.query(r), wrong, w));
}

// The inverse root is a multiplier, not the denominator of the score Div.
proof fn inverse_as_divisor(e: Environment, r: Row, b: Inputs, g: Graph, j: int)
    requires
        r.legal(),
        g.producer(e.nodes, r, b),
        input(e, b.q, r.heads * r.time * r.width),
        input(e, b.k, r.groups * r.time * r.width),
        0 <= j < r.time,
        r.width > 1,
{
    hide(eval_node);
    lemma_score(e, r, b, g, j, e.locals);
    let p = Environment { coords: seq![r.first() + j], ..e };
    let x = Cut::point(r.width as real);
    lemma_point(r.width as real);
    root::lemma_inverse_root_order(x, 1real);
    assert(x.sqrt().above(1real));
    assert(!x.reciprocal().sqrt().above(1real));
    assert(!denotes(p.at(p.locals, g.divisor), x.reciprocal().sqrt()));
}

proof fn masked_suffix(e: Environment, r: Row, b: Inputs, g: Graph, j: int, acc: Value)
    requires
        r.legal(),
        e.coords == seq![r.output],
        g.producer(e.nodes, r, b),
        input(e, b.q, r.heads * r.time * r.width),
        input(e, b.k, r.groups * r.time * r.width),
        input(e, b.v, r.groups * r.time * r.width),
        r.i() < j < r.time,
        value_valid(acc),
{
    hide(eval_node);
    lemma_domains(r, 0, 0);
    lemma_samples(e, r, b, g);
    let xs = b.samples(e, r);
    let src = r.sources(b.v);
    let a = g.apps;
    let frame = seq![Value::Int(j), acc] + e.locals;
    assert(src.slot(e, (src.position)(src.base + j), xs.values[j]));
    assert(a.operands(e, src, xs, j, acc));
    lemma_leaves(e, a, src, xs, j, acc);
    assert(denotes(e.at(frame, a.sums.mass.term), Cut::point(0real)));
    assert(denotes(e.at(frame, a.sums.weight), Cut::point(0real)));
    assert(denotes(e.at(frame, a.sums.value), xs.values[j]));
}

// A bad code in V invalidates the product even when the score is skipped.
// No Q or K data are needed to evaluate that branch.
proof fn invalid_suffix(e: Environment, r: Row, b: Inputs, g: Graph, j: int, acc: Value)
    requires
        r.legal(),
        e.coords == seq![r.output],
        g.ids.shape(e.nodes, r, g.apps, b.v),
        r.sources(b.v).vector(e),
        r.i() < j < r.time,
        !buffer_dtype_at(&e.op, b.v as int).finite(
            semantics::old_bits(&e.input, b.v as int, seq![r.position(j)]),
        ),
{
    lemma_domains(r, 0, 0);
    lemma_domains(r, j, 0);
    let src = r.sources(b.v);
    let xs = b.samples(e, r);
    let a = g.apps;
    let frame = seq![Value::Int(j), acc] + e.locals;
    lemma_coordinates(e, r, a, g.ids, b.v, xs.scores, j, acc);
    assert(!src.slot(e, (src.position)(src.base + j), xs.values[j]));
    assert(!a.indexed(e, src, xs, 0, r.time as int));
    let p = Environment { coords: seq![r.first() + j], ..e };
    assert(p.at(frame, a.choice) == Value::Real(exact(0real)));
    assert(e.at(frame, a.sums.weight) == Value::Real(exact(0real)));
    let k = r.position(j);
    let sh = semantics::buffer_shape(&e.op, &e.input, b.v as int);
    assert(positive(sh) && inside(sh, seq![k]));
    assert(size(sh.skip(1)) == 1);
    assert(size(sh) == src.length);
    lemma_small_mod(k as nat, src.length as nat);
    assert(coord(sh, k)[0] == k);
    assert(coord(sh, k) =~= seq![k]);
    let reader = Environment { coords: seq![k], ..e };
    assert(reader.at(frame, a.coord) == Value::Int(k));
    assert(reader.at(frame, a.read) == Value::Invalid);
    assert(e.at(frame, a.sums.value) == Value::Invalid);
    assert(e.at(frame, a.sums.numerator.term) == Value::Invalid);
}

} // verus!
