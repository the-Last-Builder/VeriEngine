//! The nonnegative exponential is the supremum of finite Taylor sums.
//! Both the argument and the degree may vary. No native limit witness or
//! continuity premise is needed, even when the argument is not a point.
use super::*;
use crate::opspec::value::exponential::*;

verus! {

// Zero is always available, including at the endpoint of the half-line.
// Other arguments are strictly inside the cut so a sum can be split later.
pub open spec fn sample(x: Cut, t: real) -> bool {
    t == 0real || (0real < t && x.above(t))
}

#[verifier::opaque]
pub open spec fn sums(x: Cut) -> ISet<Cut> {
    ISet::new(
        |y: Cut| exists|a: real, n: nat| sample(x, a) && y == Cut::point(#[trigger] poly(a, n)),
    )
}

impl Cut {
    /// Taylor extension on the nonnegative half-line only.
    #[verifier::opaque]
    pub open spec fn exp_nonnegative(self) -> Cut {
        Cut::sup(sums(self))
    }
}

pub open spec fn upper(a: real, n: nat) -> real {
    poly(a, n) + 2real * term(a, n + 1)
}

} // verus!
