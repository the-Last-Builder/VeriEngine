//! Exact masked exponential weights. A block carries both sums, never a
//! quotient: even an empty block can be moved to another shift and added.
use super::addition::*;
use super::exponential::*;
use super::positive::*;
use super::ring::*;
use super::ring_quotient::*;
use super::*;
use vstd::prelude::*;

verus! {

pub ghost struct Samples {
    pub scores: Seq<Cut>,
    pub values: Seq<Cut>,
    pub active: Seq<bool>,
}

pub ghost struct Totals {
    pub mass: Cut,
    pub numerator: Cut,
}

impl Totals {
    pub open spec fn zero() -> Self {
        Totals { mass: Cut::point(0real), numerator: Cut::point(0real) }
    }

    pub open spec fn wf(self) -> bool {
        self.mass.wf() && self.mass.nonnegative() && self.numerator.wf()
    }

    pub open spec fn add(self, other: Self) -> Self {
        Totals { mass: self.mass.add(other.mass), numerator: self.numerator.add(other.numerator) }
    }

    pub open spec fn scale(self, factor: Cut) -> Self {
        Totals { mass: factor.mul(self.mass), numerator: factor.mul(self.numerator) }
    }

    pub open spec fn normalized(self) -> Option<Cut> {
        if self.mass.above(0real) {
            Some(self.numerator.div(self.mass))
        } else {
            None
        }
    }
}

impl Samples {
    pub open spec fn wf(self) -> bool {
        &&& self.scores.len() == self.active.len()
        &&& self.values.len() == self.active.len()
        &&& forall|i: int|
            0 <= i < self.active.len() && #[trigger] self.active[i] ==> self.scores[i].wf()
                && self.values[i].wf()
    }

    pub open spec fn has_active(self, lo: int, hi: int) -> bool {
        exists|i: int| lo <= i < hi && self.active[i]
    }

    pub open spec fn term(self, i: int, shift: Cut) -> Totals {
        if self.active[i] {
            let weight = self.scores[i].sub(shift).exp();
            Totals { mass: weight, numerator: weight.mul(self.values[i]) }
        } else {
            Totals::zero()
        }
    }

    /// Prefix ending at `hi`, starting at `lo` (inclusive).
    pub open spec fn fold(self, lo: int, hi: int, shift: Cut) -> Totals
        decreases hi - lo,
    {
        if hi <= lo {
            Totals::zero()
        } else {
            self.fold(lo, hi - 1, shift).add(self.term(hi - 1, shift))
        }
    }
}

} // verus!
pub mod residual {
    //! Compare both accumulators to the same final reference.
    use super::*;
    use vstd::prelude::*;

    verus! {

impl Totals {
    pub open spec fn residual(self, y: Cut) -> Cut {
        self.numerator.sub(y.mul(self.mass))
    }
}

} // verus!
}

pub mod updates {
    //! Exact updates in multiply-add operand order.
    use super::*;
    use vstd::prelude::*;

    verus! {

pub open spec fn exact_update(
    xs: Samples,
    lo: int,
    i: int,
    h: Cut,
    weights: Seq<Cut>,
    mass: Seq<Cut>,
    numerator: Seq<Cut>,
) -> bool {
    let j = i - lo;
    let w = weights[i];
    &&& xs.values[i].wf()
    &&& w == (if xs.active[i] {
        xs.scores[i].sub(h).exp()
    } else {
        Cut::point(0real)
    })
    &&& mass[j + 1] == mass[j].add(w)
    &&& numerator[j + 1] == w.mul(xs.values[i]).add(numerator[j])
}

} // verus!
}
