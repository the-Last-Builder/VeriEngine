//! Native samples can approach a cut without any native real realizing the limit.
use super::*;
use crate::opspec::value::exponential::*;
use crate::opspec::value::*;
use vstd::arithmetic::power2::*;

verus! {

/// The whole tail lies in the open epsilon neighborhood, expressed using only
/// comparisons to native endpoints (no subtraction on cuts).
pub open spec fn within(f: spec_fn(nat) -> real, x: Cut, eps: real, n: nat) -> bool {
    forall|m: nat| m >= n ==> x.above(#[trigger] f(m) - eps) && x.below(f(m) + eps)
}

pub open spec fn eventually_within(f: spec_fn(nat) -> real, x: Cut, eps: real) -> bool {
    exists|n: nat| #[trigger] within(f, x, eps, n)
}

pub open spec fn converges(f: spec_fn(nat) -> real, x: Cut) -> bool {
    x.wf() && forall|eps: real| eps > 0real ==> #[trigger] eventually_within(f, x, eps)
}

/// The cell is open at its left endpoint and closed at its right.
pub open spec fn in_cell(x: Cut, d: real, k: int) -> bool {
    x.above(k as real * d) && !x.above(k as real * d + d)
}

pub open spec fn grid_index(x: Cut, n: nat) -> int {
    choose|k: int| #[trigger] in_cell(x, two(-(n as int)), k)
}

pub open spec fn approximation(x: Cut, n: nat) -> real {
    grid_index(x, n) as real * two(-(n as int))
}

pub open spec fn common(lo: spec_fn(nat) -> real, hi: spec_fn(nat) -> real, x: Cut) -> bool {
    x.wf() && forall|n: nat| #![trigger lo(n)] #![trigger hi(n)] !x.below(lo(n)) && !x.above(hi(n))
}

pub open spec fn narrower_than(
    lo: spec_fn(nat) -> real,
    hi: spec_fn(nat) -> real,
    eps: real,
) -> bool {
    exists|n: nat| #[trigger] hi(n) - lo(n) < eps
}

} // verus!
