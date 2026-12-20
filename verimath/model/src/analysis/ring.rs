//! Extend the nonnegative product to all cuts. Only the nonnegative
//! distributive law needs new lower witnesses; signs use additive inverses.
use super::addition::*;
use super::positive::*;
use super::*;

pub use super::ring_quotient as quotient;

verus! {

impl Cut {
    #[verifier::opaque]
    pub open spec fn mul(self, y: Cut) -> Cut {
        if self.nonnegative() {
            if y.nonnegative() {
                self.product(y)
            } else {
                self.product(y.neg()).neg()
            }
        } else if y.nonnegative() {
            self.neg().product(y).neg()
        } else {
            self.neg().product(y.neg())
        }
    }
}

} // verus!
