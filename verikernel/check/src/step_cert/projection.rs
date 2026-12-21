//! Column-parallel projection followed by row-parallel projection.
//! Work at an arbitrary input row and output column of (X W) V.
//! The inputs to the checked sums carry the products from each rank.
use super::flow::*;
use super::partial::Line;
use super::partition::*;
use super::tensor::*;
use super::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

pub ghost struct Projection {
    pub depth: nat,
    pub input: Line,
    pub weights: spec_fn(int, int) -> real,
    pub output: Line,
    pub columns: spec_fn(int, int, int) -> real,
    pub rows: spec_fn(int, int) -> real,
    pub values: spec_fn(int, int) -> real,
    pub weight_bound: real,
    pub column_error: real,
    pub product_error: real,
}

pub open spec fn reference(a: &Projection, j: int) -> real {
    partial::series(|d: int| (a.input)(d) * (a.weights)(d, j), 0, a.depth as int)
}

pub open spec fn hidden(a: &Projection) -> Line {
    |j: int| reference(a, j)
}

pub open spec fn projected(a: &Projection, rank: int, offset: int) -> real {
    partial::series(|d: int| (a.input)(d) * (a.columns)(rank, d, offset), 0, a.depth as int)
}

pub open spec fn columns(a: &Projection, r: &Reduction, rank: int, b: int) -> bool {
    let j = index(r, rank, b);
    &&& forall|d: int| 0 <= d < a.depth ==> #[trigger] (a.columns)(rank, d, b) == (a.weights)(d, j)
    &&& (a.rows)(rank, b) == (a.output)(j)
    &&& abs((a.rows)(rank, b)) <= a.weight_bound
    &&& abs((a.values)(rank, b) - projected(a, rank, b)) <= a.column_error
}

/// Splitting the first matrix by columns gives the same dot product for
/// each owned column. No order of summation is imposed on its implementation.
pub proof fn split(a: &Projection, r: &Reduction, rank: int, b: int)
    requires
        columns(a, r, rank, b),
    ensures
        projected(a, rank, b) == reference(a, index(r, rank, b)),
        abs((a.values)(rank, b) - reference(a, index(r, rank, b))) <= a.column_error,
{
    let x = |d: int| (a.input)(d) * (a.columns)(rank, d, b);
    let y = |d: int| (a.input)(d) * (a.weights)(d, index(r, rank, b));
    assert forall|d: int| 0 <= d < a.depth implies abs(#[trigger] x(d) - y(d)) <= 0real by {
        assert((a.columns)(rank, d, b) == (a.weights)(d, index(r, rank, b)));
    }
    stability(x, y, 0, a.depth as int, 0real);
}

pub open spec fn rounded(a: &Projection, term: real, rank: int, b: int) -> bool {
    abs(term - (a.values)(rank, b) * (a.rows)(rank, b)) <= a.product_error
}

pub open spec fn error(a: &Projection) -> real {
    a.column_error * a.weight_bound + a.product_error
}

proof fn product(a: &Projection, term: real, rank: int, b: int, j: int)
    requires
        (a.rows)(rank, b) == (a.output)(j),
        abs((a.output)(j)) <= a.weight_bound,
        abs((a.values)(rank, b) - reference(a, j)) <= a.column_error,
        rounded(a, term, rank, b),
    ensures
        abs(term - reference(a, j) * (a.output)(j)) <= error(a),
{
    let u = (a.values)(rank, b);
    let v = (a.output)(j);
    let w = reference(a, j);
    assert(abs(u * v - w * v) <= a.column_error * a.weight_bound) by (nonlinear_arith)
        requires
            abs(u - w) <= a.column_error,
            abs(v) <= a.weight_bound,
    ;
}

/// The independent contracts for the two upstream operations are local
/// to a rank. The result is a bound on the unpartitioned matrix product,
/// including all rounding in the selected kernels and collective tree.
pub proof fn equivalence(p: &Plan, i: int, m: Image, r: &Reduction, a: &Projection)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        p.step.stages@[i].reduction == Some(*r),
        stage::allowed(p, i, m),
        a.column_error >= 0real,
        a.product_error >= 0real,
        a.weight_bound >= 0real,
        forall|k: int, b: int|
            0 <= k < r.world_size && 0 <= b < r.width ==> {
                &&& columns(a, r, k, b)
                &&& rounded(a, #[trigger] reads(p, i, m, k, b), k, b)
            },
    ensures
        abs(
            Storage::F32.decode(combined(p, i, m)) - partial::series(
                |j: int| hidden(a)(j) * (a.output)(j),
                0,
                length(r),
            ),
        ) <= parallel::bound(r) + length(r) as real * error(a),
{
    let x = hidden(a);
    assert forall|j: int| 0 <= j < length(r) implies abs(
        #[trigger] stage::line(p, i, m)(j) - x(j) * (a.output)(j),
    ) <= error(a) by {
        let (k, b) = column_parallel(p, i, m, r, j);
        assert(index(r, k, b) == j);
        assert(reads(p, i, m, k, b) == stage::line(p, i, m)(j));
        assert(rounded(a, reads(p, i, m, k, b), k, b));
        assert(columns(a, r, k, b));
        split(a, r, k, b);
        product(a, reads(p, i, m, k, b), k, b, j);
    }
    assert(error(a) >= 0real) by (nonlinear_arith)
        requires
            a.column_error >= 0real,
            a.product_error >= 0real,
            a.weight_bound >= 0real,
    ;
    contraction(p, i, m, hidden(a), a.output, error(a));
}

} // verus!
