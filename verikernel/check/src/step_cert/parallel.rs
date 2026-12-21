//! End-to-end tensor-parallel theorem for one output coordinate. Apply it
//! pointwise to the lines of a tensor. Columns split without gaps, the
//! selected local sum kernels run on those slices, then all ranks combine.
use super::partial::*;
use super::partition::*;
use super::tree::*;
use super::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

pub open spec fn contributions(runs: Seq<Execution>) -> Line {
    |i: int| result(&runs[i])
}

pub open spec fn shards(
    s: &OpSpec,
    r: &Reduction,
    inputs: Seq<InputState>,
    runs: Seq<Execution>,
    x: Line,
) -> bool {
    &&& inputs.len() == runs.len() == r.world_size
    &&& forall|i: int|
        #![trigger runs[i]]
        0 <= i < runs.len() ==> {
            &&& input_valid(s, &inputs[i])
            &&& run_obligations(s, &inputs[i], &runs[i])
            &&& sliced(r, i, &inputs[i], x)
        }
}

proof fn split(x: Line, lo: int, mid: int, hi: int)
    requires
        lo <= mid <= hi,
    ensures
        partial::series(x, lo, hi) == partial::series(x, lo, mid) + partial::series(x, mid, hi),
    decreases mid - lo,
{
    if lo < mid {
        split(x, lo + 1, mid, hi);
    }
}

proof fn add(a: real, b: real, c: real, d: real)
    ensures
        abs((a + b) - (c + d)) <= abs(a - c) + abs(b - d),
{
}

proof fn accumulate(
    s: &OpSpec,
    r: &Reduction,
    inputs: Seq<InputState>,
    runs: Seq<Execution>,
    x: Line,
    n: int,
)
    requires
        partition::exact(r),
        reduction::sum(s, r),
        shards(s, r, inputs, runs, x),
        0 <= n <= r.world_size,
    ensures
        abs(prefix(contributions(runs), n) - partial::series(x, 0, start(r, n))) <= n as real * (
        r.local_error as real * two(r.exponent as int)),
    decreases n,
{
    if n > 0 {
        let m = n - 1;
        accumulate(s, r, inputs, runs, x, m);
        partial_sum(s, r, &inputs[m], &runs[m], m, x);
        advance(r, m);
        assert(0 <= m * r.width) by (nonlinear_arith)
            requires
                m >= 0,
                r.width > 0,
        ;
        split(x, 0, start(r, m), start(r, n));
        add(
            prefix(contributions(runs), m),
            result(&runs[m]),
            partial::series(x, 0, start(r, m)),
            partial::series(x, start(r, m), start(r, n)),
        );
        assert(contributions(runs)(m) == result(&runs[m]));
        let local = r.local_error as real * two(r.exponent as int);
        assert(n as real * local == m as real * local + local) by (nonlinear_arith)
            requires
                m == n - 1,
        ;
        assert(abs(prefix(contributions(runs), n) - partial::series(x, 0, start(r, n))) <= m as real
            * local + local);
    } else {
        assert(start(r, 0) == 0);
        assert(partial::series(x, 0, 0) == 0real);
    }
}

pub open spec fn bound(r: &Reduction) -> real {
    r.total_error as real * two(r.exponent as int)
}

pub open spec fn collective(r: &Reduction, t: &Tree) -> bool {
    all_ranks(t, r.world_size as int, r.add_error as real * two(r.exponent as int))
}

/// The actual bounded partial sums reduce to the unsharded mathematical
/// tensor value within the same error budget checked by the executable.
pub proof fn equivalence(
    s: &OpSpec,
    r: &Reduction,
    inputs: Seq<InputState>,
    runs: Seq<Execution>,
    x: Line,
    t: &Tree,
)
    requires
        partition::exact(r),
        reduction::sum(s, r),
        shards(s, r, inputs, runs, x),
        collective(r, t),
    ensures
        abs(combine(t, contributions(runs)) - partial::series(x, 0, start(r, r.world_size as int)))
            <= bound(r),
{
    let n = r.world_size as int;
    let unit = two(r.exponent as int);
    let a = r.local_error as int;
    let b = r.add_error as int;
    accumulate(s, r, inputs, runs, x, n);
    all_reduce(t, contributions(runs), n, b as real * unit);
    dyadic(0, r.exponent);
    assert(n as real * (a as real * unit) + (n - 1) as real * (b as real * unit)
        <= r.total_error as real * unit) by (nonlinear_arith)
        requires
            n * a + (n - 1) * b <= r.total_error,
            unit > 0real,
    ;
}

} // verus!
