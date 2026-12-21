//! Exact limits need not have a witness available to the native arithmetic solver.
//! A cut stores all strict lower bounds, never a chosen approximation. Its order
//! is inclusion; suprema are unions. Only the proofs below use infinite sets.
use vstd::prelude::*;

pub mod addition;
pub mod exponential;
pub mod exponential_weighted;
pub mod limits;
pub mod logarithm;
pub mod native;
pub mod positive;
pub mod ring;
pub mod ring_quotient;
pub mod root;
pub mod series;

verus! {

/// An open lower cut of the native ordered field. Use `wf` at every boundary.
pub ghost struct Cut {
    pub lower: ISet<real>,
}

impl Cut {
    /// `q < self`. Nonmembership alone would mean only `self <= q`.
    pub open spec fn above(self, q: real) -> bool {
        self.lower.contains(q)
    }

    /// `self < q`, with room for an intervening nonmember.
    pub open spec fn below(self, q: real) -> bool {
        exists|r: real| r < q && !#[trigger] self.above(r)
    }

    // Keep density out of ordinary order reasoning: instantiating the
    // existential on its own witness would recursively generate more points.
    #[verifier::opaque]
    pub open spec fn extends(self, p: real) -> bool {
        exists|q: real| p < q && self.above(q)
    }

    pub open spec fn wf(self) -> bool {
        &&& exists|q: real| self.above(q)
        &&& exists|q: real| !self.above(q)
        &&& forall|p: real, q: real| p < q && #[trigger] self.above(q) ==> #[trigger] self.above(p)
        &&& forall|p: real| self.above(p) ==> #[trigger] self.extends(p)
    }

    pub open spec fn le(self, y: Cut) -> bool {
        forall|q: real| self.above(q) ==> y.above(q)
    }

    pub open spec fn point(x: real) -> Cut {
        Cut { lower: ISet::new(|q: real| q < x) }
    }

    pub open spec fn sup(s: ISet<Cut>) -> Cut {
        Cut { lower: ISet::new(|q: real| exists|x: Cut| s.contains(x) && x.above(q)) }
    }
}

pub open spec fn bounds(s: ISet<Cut>, u: Cut) -> bool {
    forall|x: Cut| #[trigger] s.contains(x) ==> x.le(u)
}

} // verus!
