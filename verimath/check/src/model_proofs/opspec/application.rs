//! Proof laws for indexed exponential-weighted quotient applications.
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::quotient;
use crate::model_proofs::opspec::weighted as weighted_expr_proofs;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::weighted::application::*;
use verimath_model::opspec::expr::weighted::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn value_at(e: Environment, a: Applications, src: Sources, frame: Seq<Value>, k: int, x: Cut)
    requires
        a.shape(e.nodes, src),
        src.vector(e),
        src.slot(e, k, x),
        e.at(frame, a.value_index) == Value::Int(k),
    ensures
        denotes(e.at(frame, a.sums.value), x),
        Quantity::read(e.at(frame, a.sums.value)) == Some(Quantity::exact(x)),
{
    let b = src.buffer as int;
    let sh = semantics::buffer_shape(&e.op, &e.input, b);
    let p = seq![k];
    assert(positive(sh) && inside(sh, p));
    assert(size(sh.skip(1)) == 1);
    assert(size(sh) == src.length);
    vstd::arithmetic::div_mod::lemma_small_mod(k as nat, src.length as nat);
    assert(coord(sh, k)[0] == k);
    assert(coord(sh, k) =~= p);
    let reader = Environment { coords: p, ..e };
    let y = buffer_dtype_at(&e.op, b).decode(semantics::old_bits(&e.input, b, p));
    assert(reader.at(frame, a.coord) == Value::Int(k));
    assert(reader.at(frame, a.read) == Value::Real(exact(y)));
    assert(e.at(frame, a.sums.value) == reader.at(frame, a.read));
    cut_proofs::lemma_point(y);
    quotient::lemma_abs_point(y);
    weighted_expr_proofs::valid_weight(e.at(frame, a.sums.value), x);
}

/// Both applications have the very same evaluator result, not just equal
/// ideals. Their exact quantities are independent of the valid accumulator.
pub proof fn lemma_leaves(
    e: Environment,
    a: Applications,
    src: Sources,
    xs: Samples,
    i: int,
    acc: Value,
)
    requires
        a.shape(e.nodes, src),
        src.vector(e),
        xs.wf(),
        0 <= i < xs.active.len(),
        0 <= src.base + i < src.extent,
        src.slot(e, (src.position)(src.base + i), xs.values[i]),
        a.operands(e, src, xs, i, acc),
    ensures
        a.sums.leaves(e, xs, i, acc),
        ({
            let frame = seq![Value::Int(i), acc] + e.locals;
            let m = e.at(frame, a.sums.mass.term);
            let w = e.at(frame, a.sums.weight);
            let mass = xs.term(i, Cut::point(0real)).mass;
            &&& m == w
            &&& denotes(m, mass) && denotes(w, mass)
            &&& mass.above(0real) == xs.active[i]
            &&& Quantity::read(e.at(frame, a.sums.value)) == Some(Quantity::exact(xs.values[i]))
        }),
{
    let frame = seq![Value::Int(i), acc] + e.locals;
    let j = src.base + i;
    weighted_expr_proofs::lemma_masked_weight(
        e,
        frame,
        xs,
        i,
        a.sums.mass.term,
        a.mass_index,
        src.extent,
        j,
        a.choice,
        a.mask,
        a.zero,
        a.exp,
        a.score,
    );
    weighted_expr_proofs::lemma_masked_weight(
        e,
        frame,
        xs,
        i,
        a.sums.weight,
        a.weight_index,
        src.extent,
        j,
        a.choice,
        a.mask,
        a.zero,
        a.exp,
        a.score,
    );
    let producer = Environment { coords: seq![j], ..e };
    assert(e.at(frame, a.sums.mass.term) == producer.at(frame, a.choice));
    assert(e.at(frame, a.sums.weight) == producer.at(frame, a.choice));
    value_at(e, a, src, frame, (src.position)(j), xs.values[i]);
}

pub proof fn lemma_paired(
    e: Environment,
    a: Applications,
    src: Sources,
    xs: Samples,
    lo: int,
    hi: int,
)
    requires
        a.indexed(e, src, xs, lo, hi),
    ensures
        a.sums.paired(e, xs, lo, hi),
{
    assert forall|i: int, acc: Value|
        lo <= i < hi && value_valid(acc) implies #[trigger] a.sums.leaves(e, xs, i, acc) by {
        assert(src.slot(e, (src.position)(src.base + i), xs.values[i]));
        lemma_leaves(e, a, src, xs, i, acc);
    }
}

pub proof fn lemma_indexed_quotient(
    e: Environment,
    a: Applications,
    src: Sources,
    xs: Samples,
    lo: int,
    hi: int,
    mass: ValueId,
    numerator: ValueId,
    root: ValueId,
    shift: Cut,
)
    requires
        a.indexed(e, src, xs, lo, hi),
        shift.wf(),
        e.seeded(mass, a.sums.mass.step, lo, hi),
        e.seeded(numerator, a.sums.numerator.step, lo, hi),
        node_at(e.nodes, root) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: numerator, rhs: mass },
        ),
    ensures
        a.sums.paired(e, xs, lo, hi),
        ({
            let m = e.at(e.locals, mass);
            let n = e.at(e.locals, numerator);
            let v = e.at(e.locals, root);
            let p = xs.fold(lo, hi, Cut::point(0real));
            let shifted = xs.fold(lo, hi, shift);
            &&& denotes(m, p.mass) && denotes(n, p.numerator)
            &&& v == eval_binary(BinaryOp::Div, n, m)
            &&& p.mass.above(0real) == xs.has_active(lo, hi)
            &&& value_valid(v) == xs.has_active(lo, hi)
            &&& !xs.has_active(lo, hi) ==> v == Value::Invalid && shifted.normalized() == None
            &&& xs.has_active(lo, hi) ==> {
                &&& denotes(v, p.numerator.div(p.mass))
                &&& shifted.normalized() == Some(Quantity::read(v)->Some_0.x)
                &&& Quantity::read(v)->Some_0.mag == Quantity::read(n)->Some_0.mag.div(p.mass.abs())
            }
        }),
{
    lemma_paired(e, a, src, xs, lo, hi);
    weighted_expr_proofs::lemma_quotient(e, a.sums, xs, lo, hi, mass, numerator, root, shift);
}

} // verus!
