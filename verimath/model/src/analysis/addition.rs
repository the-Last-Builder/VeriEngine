//! Signed arithmetic on open cuts. A lower bound on a sum needs two lower
//! bounds; a lower bound on a negation needs a strict upper bound.
use super::*;

verus! {

impl Cut {
    #[verifier::opaque]
    pub open spec fn add(self, y: Cut) -> Cut {
        Cut {
            lower: ISet::new(
                |q: real|
                    exists|a: real, b: real| #[trigger]
                        self.above(a) && #[trigger] y.above(b) && q < a + b,
            ),
        }
    }

    #[verifier::opaque]
    pub open spec fn neg(self) -> Cut {
        Cut { lower: ISet::new(|q: real| self.below(-q)) }
    }

    pub open spec fn sub(self, y: Cut) -> Cut {
        self.add(y.neg())
    }
}

} // verus!
