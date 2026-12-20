//! The Taylor construction on nonnegative arguments extends to the entire
//! additive group by reciprocation. No step chooses a native irrational.
use super::addition::*;
use super::positive::*;
use super::series::*;
use super::*;

pub use super::exponential_weighted as weighted;

verus! {

impl Cut {
    #[verifier::opaque]
    pub open spec fn exp(self) -> Cut {
        if self.nonnegative() {
            self.exp_nonnegative()
        } else {
            self.neg().exp_nonnegative().reciprocal()
        }
    }
}

} // verus!
