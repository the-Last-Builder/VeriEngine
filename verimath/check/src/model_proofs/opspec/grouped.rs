//! Proof laws for grouped multi-head coordinate decomposition and masked weighted applications.
use super::application::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::expr::weighted::application::grouped::*;
use verimath_model::opspec::expr::weighted::application::*;
use verimath_model::opspec::expr::weighted::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// The evaluator uses floor of a real quotient, not the integer operators
/// used to define the layout. Connect both the quotient and the remainder.
proof fn division(x: int, stride: int)
    requires
        stride > 0,
    ensures
        int_floor_div(x, stride) == x / stride,
        x - stride * int_floor_div(x, stride) == x % stride,
{
    let q = x / stride;
    let r = x % stride;
    lemma_fundamental_div_mod(x, stride);
    lemma_mod_bound(x, stride);
    let z = x as real / stride as real;
    let lower = q as real;
    assert(lower <= z < lower + 1real) by (nonlinear_arith)
        requires
            lower == q as real,
            z == x as real / stride as real,
            x == stride * q + r,
            0 <= r < stride,
    ;
    let actual = floor(z) as real;
    assert(actual <= z < actual + 1real);
}

proof fn split(x: int, rows: int, stride: int)
    requires
        stride > 0,
        0 <= x < rows * stride,
    ensures
        0 <= x / stride < rows,
        0 <= x % stride < stride,
        x == (x / stride) * stride + x % stride,
{
    lemma_fundamental_div_mod(x, stride);
    lemma_mod_bound(x, stride);
    lemma_mul_is_commutative(stride, x / stride);
    if x / stride >= rows {
        lemma_mul_inequality(rows, x / stride, stride);
    }
    if x / stride < 0 {
        lemma_mul_inequality(x / stride, -1, stride);
    }
}

proof fn join(row: int, col: int, rows: int, stride: int)
    requires
        0 <= row < rows,
        0 <= col < stride,
    ensures
        0 <= row * stride + col < rows * stride,
        (row * stride + col) / stride == row,
        (row * stride + col) % stride == col,
{
    lemma_mul_inequality(0, row, stride);
    lemma_mul_inequality(row + 1, rows, stride);
    lemma_mul_is_distributive_add_other_way(stride, row, 1);
    lemma_fundamental_div_mod_converse(row * stride + col, stride, row, col);
}

/// For any feature of the dot, including the output component, all three
/// flat addresses are in range. The inverse equations exclude aliasing.
pub proof fn lemma_domains(r: Row, j: int, d: int)
    requires
        r.legal(),
        0 <= j < r.time,
        0 <= d < r.width,
    ensures
        0 <= r.head() < r.heads,
        r.heads / r.groups == r.per_group && r.heads % r.groups == 0,
        0 <= r.group() < r.groups,
        r.group() * r.per_group <= r.head() < (r.group() + 1) * r.per_group,
        0 <= r.i() < r.time,
        0 <= r.component() < r.width,
        0 <= r.query() < r.heads * r.time,
        r.query() == r.head() * r.time + r.i(),
        r.output == r.query() * r.width + r.component(),
        0 <= r.first() + j < r.heads * r.time * r.time,
        (r.first() + j) / r.time as int == r.query(),
        (r.first() + j) % r.time as int == j,
        0 <= r.key(j) < r.groups * r.time,
        r.key(j) / r.time as int == r.group(),
        r.key(j) % r.time as int == j,
        0 <= r.query() * r.width + d < r.heads * r.time * r.width,
        0 <= r.key(j) * r.width + d < r.groups * r.time * r.width,
        0 <= r.position(j) < r.groups * r.time * r.width,
        r.position(j) / r.width as int == r.key(j),
        r.position(j) % r.width as int == r.component(),
{
    let w = r.width as int;
    let t = r.time as int;
    let g = r.per_group as int;
    split(r.output, r.heads * t, w);
    split(r.query(), r.heads, t);
    split(r.head(), r.groups, g);
    lemma_mul_is_commutative(r.groups, g);
    lemma_fundamental_div_mod_converse(r.heads, r.groups, g, 0);
    lemma_mul_is_distributive_add_other_way(g, r.group(), 1);
    join(r.query(), j, r.heads * t, t);
    join(r.group(), j, r.groups, t);
    join(r.query(), d, r.heads * t, w);
    join(r.key(j), d, r.groups * t, w);
    join(r.key(j), r.component(), r.groups * t, w);
}

// Evaluate one strict edge without exposing the recursive evaluator for
// every other referenced node, including unrelated folds and casts.
proof fn edge(e: Environment, f: Seq<Value>, id: ValueId, op: BinaryOp, x: ValueId, y: ValueId)
    requires
        binary(e.nodes, id, op, x, y),
        op != BinaryOp::And,
        op != BinaryOp::Or,
    ensures
        e.at(f, id) == eval_binary(op, e.at(f, x), e.at(f, y)),
{
    hide(eval_binary);
}

proof fn leaves(
    p: Environment,
    frame: Seq<Value>,
    r: Row,
    a: Applications,
    ids: Indices,
    buffer: u32,
    k: int,
)
    requires
        p.coords == seq![k],
        ids.shape(p.nodes, r, a, buffer),
    ensures
        p.at(frame, ids.pair) == Value::Int(k),
        p.at(frame, ids.time) == Value::Int(r.time as int),
        p.at(frame, ids.per_group) == Value::Int(r.per_group as int),
        p.at(frame, ids.feature_width) == Value::Int(r.width as int),
        p.at(frame, a.zero) == Value::Real(exact(0real)),
{
    hide(eval_binary);
    hide(eval_unary);
    hide(eval_steps);
    reveal(verimath_model::dy_to_rat);
    reveal(verimath_model::dy_int_to_rat);
    assert(real_dy(CoreDy { m: 0, e: 0 }) == 0real);
}

/// No local is read here. This applies both at the weight in either sum
/// and under the extra feature/accumulator bindings of the score fold.
pub proof fn lemma_producer(
    e: Environment,
    r: Row,
    a: Applications,
    ids: Indices,
    buffer: u32,
    j: int,
    frame: Seq<Value>,
)
    requires
        r.legal(),
        ids.shape(e.nodes, r, a, buffer),
        0 <= j < r.time,
    ensures
        ({
            let p = Environment { coords: seq![r.first() + j], ..e };
            &&& p.at(frame, ids.query) == Value::Int(r.query())
            &&& p.at(frame, ids.head) == Value::Int(r.head())
            &&& p.at(frame, ids.group) == Value::Int(r.group())
            &&& p.at(frame, ids.i) == Value::Int(r.i())
            &&& p.at(frame, ids.j) == Value::Int(j)
            &&& p.at(frame, ids.key) == Value::Int(r.key(j))
            &&& p.at(frame, ids.feature_width) == Value::Int(r.width as int)
            &&& p.at(frame, ids.query_base) == Value::Int(r.query() * r.width)
            &&& p.at(frame, ids.key_base) == Value::Int(r.key(j) * r.width)
            &&& p.at(frame, a.mask) == Value::Bool(r.i() < j)
            &&& p.at(frame, a.zero) == Value::Real(exact(0real))
        }),
{
    hide(eval_node);
    hide(quantity::binary);
    let k = r.first() + j;
    let p = Environment { coords: seq![k], ..e };
    lemma_domains(r, j, 0);
    division(k, r.time as int);
    division(r.query(), r.time as int);
    division(r.head(), r.per_group as int);
    leaves(p, frame, r, a, ids, buffer, k);
    edge(p, frame, ids.query, BinaryOp::FloorDiv, ids.pair, ids.time);
    edge(p, frame, ids.i, BinaryOp::Mod, ids.query, ids.time);
    edge(p, frame, ids.j, BinaryOp::Mod, ids.pair, ids.time);
    edge(p, frame, ids.head, BinaryOp::FloorDiv, ids.query, ids.time);
    edge(p, frame, ids.group, BinaryOp::FloorDiv, ids.head, ids.per_group);
    edge(p, frame, ids.group_base, BinaryOp::Mul, ids.group, ids.time);
    edge(p, frame, ids.key, BinaryOp::Add, ids.group_base, ids.j);
    edge(p, frame, ids.query_base, BinaryOp::Mul, ids.query, ids.feature_width);
    edge(p, frame, ids.key_base, BinaryOp::Mul, ids.key, ids.feature_width);
    edge(p, frame, a.mask, BinaryOp::Lt, ids.i, ids.j);
}

/// Exactly the score obligation remains. In particular a masked producer
/// does not excuse an out-of-domain V application.
pub proof fn lemma_coordinates(
    e: Environment,
    r: Row,
    a: Applications,
    ids: Indices,
    buffer: u32,
    scores: Seq<Cut>,
    j: int,
    acc: Value,
)
    requires
        r.legal(),
        e.coords == seq![r.output],
        ids.shape(e.nodes, r, a, buffer),
        0 <= j < r.time,
        scores.len() == r.time,
    ensures
        ({
            let src = r.sources(buffer);
            let xs = r.samples(e, buffer, scores);
            let frame = seq![Value::Int(j), acc] + e.locals;
            let k = src.base + j;
            let p = Environment { coords: seq![k], ..e };
            &&& 0 <= k < src.extent
            &&& e.at(frame, ids.first) == Value::Int(r.first())
            &&& e.at(frame, a.mass_index) == Value::Int(k)
            &&& e.at(frame, a.weight_index) == Value::Int(k)
            &&& xs.active[j] == (j <= r.i())
            &&& p.at(frame, a.mask) == Value::Bool(!xs.active[j])
            &&& p.at(frame, a.zero) == Value::Real(exact(0real))
            &&& e.at(frame, ids.key_at) == Value::Int(r.key(j))
            &&& e.at(frame, ids.component) == Value::Int(r.component())
            &&& (src.position)(k) == r.position(j)
            &&& 0 <= (src.position)(k) < src.length
            &&& e.at(frame, a.value_index) == Value::Int((src.position)(k))
            &&& a.operands(e, src, xs, j, acc) == (j <= r.i() ==> denotes(
                p.at(frame, a.score),
                scores[j],
            ))
        }),
{
    hide(quantity::binary);
    hide(eval_unary);
    hide(eval_steps);
    let frame = seq![Value::Int(j), acc] + e.locals;
    lemma_domains(r, j, 0);
    division(r.output, r.width as int);
    assert(e.at(frame, ids.output) == Value::Int(r.output));
    assert(e.at(frame, ids.width) == Value::Int(r.width as int));
    assert(e.at(frame, ids.stride) == Value::Int(r.time as int));
    assert(e.at(frame, ids.row) == Value::Int(r.query()));
    assert(e.at(frame, ids.first) == Value::Int(r.first()));
    assert(e.at(frame, ids.mass_local) == Value::Int(j));
    assert(e.at(frame, ids.weight_local) == Value::Int(j));
    assert(e.at(frame, a.weight_index) == Value::Int(r.first() + j));
    lemma_producer(e, r, a, ids, buffer, j, frame);
    assert(e.at(frame, ids.key_at) == Value::Int(r.key(j)));
    assert(e.at(frame, ids.value_base) == Value::Int(r.key(j) * r.width));
    assert(e.at(frame, ids.component) == Value::Int(r.component()));
    assert(e.at(frame, a.value_index) == Value::Int(r.position(j)));
}

pub proof fn lemma_activity(e: Environment, r: Row, buffer: u32, scores: Seq<Cut>)
    requires
        r.legal(),
    ensures
        ({
            let xs = r.samples(e, buffer, scores);
            &&& xs.has_active(0, r.time as int)
            &&& xs.active[0] && xs.active[r.i()]
            &&& forall|j: int| 0 <= j < r.time ==> #[trigger] xs.active[j] == (j <= r.i())
        }),
{
    lemma_domains(r, 0, 0);
    assert(r.samples(e, buffer, scores).active[0]);
}

/// Source data are the old tensor, including on the masked suffix. No
/// value-read equality or caller-supplied sample values are needed.
pub proof fn lemma_slot(e: Environment, r: Row, buffer: u32, scores: Seq<Cut>, j: int)
    requires
        r.legal(),
        0 <= j < r.time,
        semantics::buffer_input_ok(&e.op, &e.input, buffer as int),
        readable_buffer(&e.op, buffer as int),
        !buffer_dtype_at(&e.op, buffer as int).integer(),
        semantics::buffer_shape(&e.op, &e.input, buffer as int) == seq![
            r.groups * r.time * r.width,
        ],
    ensures
        ({
            let src = r.sources(buffer);
            let xs = r.samples(e, buffer, scores);
            &&& src.vector(e)
            &&& 0 <= src.base + j < src.extent
            &&& xs.values[j].wf()
            &&& src.slot(e, (src.position)(src.base + j), xs.values[j])
        }),
{
    let b = buffer as int;
    let dtype = buffer_dtype_at(&e.op, b);
    lemma_domains(r, j, 0);
    let p = seq![r.position(j)];
    assert(inside(semantics::buffer_shape(&e.op, &e.input, b), p));
    let bits = semantics::old_bits(&e.input, b, p);
    assert(dtype.finite(bits));
    cut_proofs::lemma_point(dtype.decode(bits));
}

/// Feed `lemma_indexed_quotient` directly once the active dot scores have
/// been proved in their respective producer environments.
pub proof fn lemma_indexed(
    e: Environment,
    r: Row,
    a: Applications,
    ids: Indices,
    buffer: u32,
    scores: Seq<Cut>,
)
    requires
        r.legal(),
        e.coords == seq![r.output],
        ids.shape(e.nodes, r, a, buffer),
        semantics::buffer_input_ok(&e.op, &e.input, buffer as int),
        readable_buffer(&e.op, buffer as int),
        !buffer_dtype_at(&e.op, buffer as int).integer(),
        semantics::buffer_shape(&e.op, &e.input, buffer as int) == seq![
            r.groups * r.time * r.width,
        ],
        scores.len() == r.time,
        forall|j: int, acc: Value|
            0 <= j <= r.i() && value_valid(acc) ==> #[trigger] denotes(
                r.score_at(e, a, j, acc),
                scores[j],
            ),
    ensures
        ({
            let xs = r.samples(e, buffer, scores);
            &&& a.indexed(e, r.sources(buffer), xs, 0, r.time as int)
            &&& xs.has_active(0, r.time as int)
        }),
{
    hide(eval_node);
    let src = r.sources(buffer);
    let xs = r.samples(e, buffer, scores);
    lemma_activity(e, r, buffer, scores);
    lemma_slot(e, r, buffer, scores, 0);
    assert forall|j: int| 0 <= j < r.time implies {
        &&& 0 <= src.base + j < src.extent
        &&& #[trigger] src.slot(e, (src.position)(src.base + j), xs.values[j])
    } by {
        lemma_slot(e, r, buffer, scores, j);
    }
    assert forall|j: int|
        0 <= j < xs.active.len() && #[trigger] xs.active[j] implies xs.scores[j].wf()
        && xs.values[j].wf() by {
        lemma_slot(e, r, buffer, scores, j);
        assert(value_valid(Value::Int(0)));
        assert(denotes(r.score_at(e, a, j, Value::Int(0)), scores[j]));
    }
    assert(xs.wf());
    assert forall|j: int, acc: Value|
        0 <= j < r.time && value_valid(acc) implies #[trigger] a.operands(e, src, xs, j, acc) by {
        lemma_coordinates(e, r, a, ids, buffer, scores, j, acc);
        assert(j <= r.i() ==> denotes(r.score_at(e, a, j, acc), scores[j]));
    }
}

} // verus!
