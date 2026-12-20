//! An order-theoretic inverse of the strict, positive exponential.
//! Only a finite, one-sided continuity bound is needed to rule out a gap.
use super::exponential::*;
use super::*;

verus! {

impl Cut {
    /// A logarithm has a well-formed cut precisely on the positive domain.
    #[verifier::opaque]
    pub open spec fn log(self) -> Cut {
        Cut { lower: ISet::new(|q: real| !self.le(Cut::point(q).exp())) }
    }
}

} // verus!
