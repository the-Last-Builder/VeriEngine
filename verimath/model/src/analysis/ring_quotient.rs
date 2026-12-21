//! Signed division reduces to the positive reciprocal of the actual divisor's
//! absolute value. The numerator's error scale uses that same reciprocal.
use super::addition::*;
use super::positive::*;
use super::ring::*;
use super::*;
use vstd::prelude::*;

verus! {

impl Cut {
    pub open spec fn abs(self) -> Cut {
        if self.nonnegative() {
            self
        } else {
            self.neg()
        }
    }

    /// Meaningful only for well-formed operands and a nonzero divisor.
    #[verifier::opaque]
    pub open spec fn div(self, y: Cut) -> Cut {
        let r = y.abs().reciprocal();
        self.mul(
            if y.nonnegative() {
                r
            } else {
                r.neg()
            },
        )
    }
}

} // verus!
