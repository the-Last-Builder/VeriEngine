//! Agreement on native points is an equality of graphs. A completed result
//! need not be a point, and no native limit or inverse is postulated.
use super::limits::*;
use super::*;
use crate::opspec::value;
use crate::opspec::value::exponential::*;

verus! {

impl Cut {
    /// Project only a represented point. A non-native ideal has no substitute.
    pub open spec fn native(self) -> Option<real> {
        if exists|r: real| self == Cut::point(r) {
            Some(choose|r: real| self == Cut::point(r))
        } else {
            None
        }
    }
}

} // verus!
