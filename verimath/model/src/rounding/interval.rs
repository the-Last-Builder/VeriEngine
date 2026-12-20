//! Canonical F32 rounding from open real enclosures. Unlike `rn_cell`, the
//! enclosed value need not be rational. Ties are excluded at both ends.
use super::*;

pub use super::completed;

verus! {

/// The exact adjacent midpoints of a positive finite code with two neighbors.
/// The gaps need not be equal, e.g. at a power of two.
pub open spec fn strict_cell(b: int, lo: real, hi: real) -> bool {
    let t = Storage::F32;
    &&& 0real < lo < hi
    &&& 0 < b < t.sign_bit()
    &&& t.finite(b)
    &&& t.finite(b + 1)
    &&& 2real * lo == t.decode(b - 1) + t.decode(b)
    &&& 2real * hi == t.decode(b) + t.decode(b + 1)
}

} // verus!
