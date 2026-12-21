//! End-to-end error bound for the selected kernels and an FP32 sum collective.
//! The rank order may differ at each output coordinate.
use super::allreduce::*;
use super::budget::*;
use super::*;
use verimath_model::number::CoreValueRange;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

pub open spec fn words(runs: Seq<Execution>) -> Words {
    |i: int| partial::word(&runs[i])
}

proof fn source(s: &OpSpec, r: &Reduction, v: CoreValueRange, inp: &InputState, j: int)
    requires
        reduction::sum(s, r),
        s.domain.buffers@[0].value_range == Some(v),
        input_valid(s, inp),
        0 <= j < r.width,
    ensures
        abs(partial::line(inp)(j)) <= amplitude(v),
{
    let p = seq![j];
    let sh = seq![r.width as int];
    assert(buffer_shape(s, inp, 0) =~= sh);
    assert(buffer_input_ok(s, inp, 0));
    assert(inside(sh, p));
    let t = (inp.tensors)(0);
    assert(input_bits_value_ok(Storage::F32, (t.at)(p), Some(v)));
    assert(partial::line(inp)(j) == Storage::F32.decode((t.at)(p)));
}

proof fn magnitude(s: &OpSpec, r: &Reduction, v: CoreValueRange, inp: &InputState, j: int)
    requires
        reduction::sum(s, r),
        s.domain.buffers@[0].value_range == Some(v),
        input_valid(s, inp),
        0 <= j <= r.width,
    ensures
        abs(partial::series(partial::line(inp), j, r.width as int)) <= (r.width - j) as real
            * amplitude(v),
    decreases r.width - j,
{
    if j < r.width {
        magnitude(s, r, v, inp, j + 1);
        source(s, r, v, inp, j);
        let a = amplitude(v);
        let n = (r.width - j) as real;
        assert(n * a == (r.width - (j + 1)) as real * a + a) by (nonlinear_arith)
            requires
                n == (r.width - (j + 1)) as real + 1real,
        ;
    }
}

proof fn cap(
    s: &OpSpec,
    r: &Reduction,
    v: CoreValueRange,
    inputs: Seq<InputState>,
    runs: Seq<Execution>,
    x: partial::Line,
)
    requires
        partition::exact(r),
        reduction::sum(s, r),
        s.domain.buffers@[0].value_range == Some(v),
        parallel::shards(s, r, inputs, runs, x),
    ensures
        bounded(words(runs), r.world_size as int, budget::limit(r, v)),
{
    assert forall|i: int| 0 <= i < r.world_size implies Storage::F32.finite(
        #[trigger] words(runs)(i),
    ) && abs(Storage::F32.decode(words(runs)(i))) <= budget::limit(r, v) by {
        partial::partial_sum(s, r, &inputs[i], &runs[i], i, x);
        magnitude(s, r, v, &inputs[i], 0);
    }
}

/// Every local input must be a consecutive slice of the same line. No
/// separate bound on the collective's actual rounding errors is required.
pub proof fn equivalence(
    s: &OpSpec,
    r: &Reduction,
    inputs: Seq<InputState>,
    runs: Seq<Execution>,
    x: partial::Line,
    t: &Order,
)
    requires
        partition::exact(r),
        reduction::sum(s, r),
        covered(r, s),
        parallel::shards(s, r, inputs, runs, x),
        permutation(t, r.world_size as int),
    ensures
        Storage::F32.finite(allreduce::sum(t, words(runs))),
        abs(value(t, words(runs)) - partial::series(x, 0, partition::start(r, r.world_size as int)))
            <= parallel::bound(r),
{
    let f = words(runs);
    let n = r.world_size as int;
    let tree = observed(t, f);
    if n == 1 {
        allreduce::positive(t);
        assert(t is Rank);
        assert(t->Rank_0 == 0);
        partial::partial_sum(s, r, &inputs[0], &runs[0], 0, x);
    } else {
        let v = s.domain.buffers@[0].value_range->Some_0;
        cap(s, r, v, inputs, runs, x);
        partial::dyadic(0, r.exponent);
        let unit = two(r.exponent as int);
        let m = amplitude(v);
        assert(budget::limit(r, v) >= 0real && budget::add(r) >= 0real) by (nonlinear_arith)
            requires
                m >= 0real,
                unit > 0real,
                budget::limit(r, v) == r.width as real * m + r.local_error as real * unit,
                budget::add(r) == r.add_error as real * unit,
        ;
        subtree(t, f, n, budget::limit(r, v), budget::add(r));
    }
    assert(tree::valid(&tree, n, budget::add(r)));
    assert forall|i: int| 0 <= i < n implies #[trigger] tree::multiplicity(&tree, i) == 1 by {
        interpret(t, f, i);
    }
    interpret(t, f, 0);
    assert(line(f) =~= parallel::contributions(runs));
    parallel::equivalence(s, r, inputs, runs, x, &tree);
}

} // verus!
