//! Square roots are constructed by an order test, not by choosing from a
//! potentially empty set of native witnesses.
use super::*;

verus! {

impl Cut {
    pub open spec fn sqrt(self) -> Cut {
        Cut { lower: ISet::new(|q: real| q < 0real || self.above(q * q)) }
    }
}

} // verus!
