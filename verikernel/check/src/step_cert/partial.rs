//! Link the decoded sum expression to its exact series of input elements.
//! A line can be any output coordinate's column contributions, including
//! per-column products passed from an earlier stage.
use super::reduction::*;
use super::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, ReduceKind};
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub type Line = spec_fn(int) -> real;

pub open spec fn series(x: Line, lo: int, hi: int) -> real
    decreases
            if hi > lo {
                hi - lo
            } else {
                0int
            },
{
    if lo >= hi {
        0real
    } else {
        x(lo) + series(x, lo + 1, hi)
    }
}

pub open spec fn sliced(r: &Reduction, rank: int, inp: &InputState, x: Line) -> bool {
    forall|j: int|
        0 <= j < r.width ==> Storage::F32.decode(#[trigger] old_bits(inp, 0, seq![j])) == x(
            partition::index(r, rank, j),
        )
}

pub open spec fn word(run: &Execution) -> int {
    (run.bits)(1, seq![0int])
}

pub open spec fn result(run: &Execution) -> real {
    Storage::F32.decode(word(run))
}

pub proof fn dyadic(m: i128, e: i64)
    ensures
        real_dy(CoreDy { m, e }) == m as real * two(e as int),
        two(e as int) > 0real,
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    if e >= 0 {
        lemma_pow2_pos(e as nat);
        let d = pow2(e as nat) as int;
        assert((m * d) as real / 1real == m as real * d as real) by (nonlinear_arith);
    } else {
        lemma_pow2_pos((-e) as nat);
        let d = pow2((-e) as nat) as real;
        assert(m as real / d == m as real * (1real / d) && 1real / d > 0real) by (nonlinear_arith)
            requires
                d > 0real,
        ;
    }
}

proof fn read(s: &OpSpec, r: &Reduction, inp: &InputState, j: int)
    requires
        reduction::sum(s, r),
        input_valid(s, inp),
        0 <= j < r.width,
    ensures
        eval_node(s, s.math.nodes@, inp, seq![0int], seq![Value::Int(j)], &id(5)) == Value::Real(
            exact(Storage::F32.decode(old_bits(inp, 0, seq![j]))),
        ),
{
    let sh = seq![r.width as int];
    assert(buffer_shape(s, inp, 0) =~= sh);
    assert(buffer_input_ok(s, inp, 0));
    assert(inside(sh, seq![j]));
    assert((inp.tensors)(0).dims == sh);
    assert(Storage::F32.finite(((inp.tensors)(0).at)(seq![j])));
    assert(sh.skip(1) =~= Seq::<int>::empty());
    assert(size(sh.skip(1)) == 1);
    assert(size(sh) == r.width);
    vstd::arithmetic::div_mod::lemma_small_mod(j as nat, r.width as nat);
    assert(coord(sh, j) =~= seq![j]);
    let nodes = s.math.nodes@;
    let frame = seq![Value::Int(j)];
    assert(eval_node(s, nodes, inp, seq![0int], frame, &id(4)) == Value::Int(j));
    assert(eval_node(s, nodes, inp, seq![j], frame, &id(0)) == Value::Int(j));
    assert(eval_node(s, nodes, inp, seq![j], frame, &id(1)) == Value::Real(
        exact(Storage::F32.decode(old_bits(inp, 0, seq![j]))),
    ));
}

pub open spec fn line(inp: &InputState) -> Line {
    |j: int| Storage::F32.decode(old_bits(inp, 0, seq![j]))
}

spec fn rest(s: &OpSpec, r: &Reduction, inp: &InputState, i: int, a: Number) -> Value {
    eval_steps(
        s,
        s.math.nodes@,
        inp,
        seq![0int],
        seq![],
        Some(ReduceKind::Sum),
        id(5),
        i,
        r.width as int,
        Value::Real(a),
    )
}

proof fn accumulate(s: &OpSpec, r: &Reduction, inp: &InputState, i: int, a: Number)
    requires
        reduction::sum(s, r),
        input_valid(s, inp),
        0 <= i <= r.width,
        value_valid(Value::Real(a)),
    ensures
        rest(s, r, inp, i, a) is Real,
        rest(s, r, inp, i, a)->Real_0.x == a.x + series(line(inp), i, r.width as int),
    decreases r.width - i,
{
    if i < r.width {
        read(s, r, inp, i);
        let x = line(inp)(i);
        let next = a.plus(exact(x));
        assert(abs(a.x + x) <= abs(a.x) + abs(x));
        assert(value_valid(Value::Real(next)));
        assert(seq![Value::Int(i)] + Seq::<Value>::empty() =~= seq![Value::Int(i)]);
        assert(rest(s, r, inp, i, a) == rest(s, r, inp, i + 1, next));
        accumulate(s, r, inp, i + 1, next);
    }
}

proof fn reference(s: &OpSpec, r: &Reduction, inp: &InputState)
    requires
        partition::exact(r),
        reduction::sum(s, r),
        input_valid(s, inp),
    ensures
        eval_expr(s, inp, seq![0int], seq![], &id(6)) is Real,
        eval_expr(s, inp, seq![0int], seq![], &id(6))->Real_0.x == series(
            line(inp),
            0,
            r.width as int,
        ),
{
    read(s, r, inp, 0);
    let a = exact(line(inp)(0));
    let nodes = s.math.nodes@;
    assert(seq![Value::Int(0)] + Seq::<Value>::empty() =~= seq![Value::Int(0)]);
    assert(eval_node(s, nodes, inp, seq![0int], seq![], &id(2)) == Value::Int(0));
    assert(eval_node(s, nodes, inp, seq![0int], seq![], &id(3)) == Value::Int(r.width as int));
    assert(eval_expr(s, inp, seq![0int], seq![], &id(6)) == rest(s, r, inp, 1, a));
    accumulate(s, r, inp, 1, a);
}

proof fn shifted(r: &Reduction, rank: int, inp: &InputState, x: Line, j: int)
    requires
        sliced(r, rank, inp, x),
        0 <= j <= r.width,
    ensures
        series(line(inp), j, r.width as int) == series(
            x,
            partition::index(r, rank, j),
            partition::start(r, rank + 1),
        ),
    decreases r.width - j,
{
    partition::advance(r, rank);
    if j < r.width {
        shifted(r, rank, inp, x, j + 1);
        assert(line(inp)(j) == x(partition::index(r, rank, j)));
    }
}

pub proof fn partial_sum(
    s: &OpSpec,
    r: &Reduction,
    inp: &InputState,
    run: &Execution,
    rank: int,
    x: Line,
)
    requires
        partition::exact(r),
        reduction::sum(s, r),
        input_valid(s, inp),
        run_obligations(s, inp, run),
        sliced(r, rank, inp, x),
    ensures
        Storage::F32.finite(word(run)),
        abs(result(run) - series(line(inp), 0, r.width as int)) <= budget::local(r),
        abs(result(run) - series(x, partition::start(r, rank), partition::start(r, rank + 1)))
            <= r.local_error as real * two(r.exponent as int),
{
    reference(s, r, inp);
    shifted(r, rank, inp, x, 0);
    let p = seq![0int];
    assert(buffer_shape(s, inp, 1) =~= seq![1int]);
    assert(inside(buffer_shape(s, inp, 1), p));
    assert(s.math.outputs@[0].body == id(6));
    assert(output_value_ok(s, inp, run, 1, p, &id(6)));
    if let Some(verimath_model::opspec::TolerancePolicy::Bounded { abs_tol, rel_tol, .. }) =
        resolved_policy(s, 1) {
        dyadic(abs_tol.m, abs_tol.e);
        dyadic(rel_tol.m, rel_tol.e);
        assert(real_dy(rel_tol) == 0real);
    }
}

} // verus!
