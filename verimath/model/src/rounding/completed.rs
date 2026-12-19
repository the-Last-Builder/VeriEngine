//! F32 totality and cell proofs for the shared completed rounding relation.
use super::interval::*;
use super::*;
use crate::analysis::*;
use crate::opspec::value::*;
use crate::opspec::Storage;
use vstd::prelude::*;

pub use super::codes;

verus! {

/// Strict distance order. Neither direction holds for equal values (including
/// the two zeros) or at an exact midpoint.
pub open spec fn closer(x: Cut, u: real, v: real) -> bool {
    let m = (u + v) / 2real;
    (u < v && x.below(m)) || (v < u && x.above(m))
}

/// The two distance conditions in `Storage::nearest_candidate`, with parity
/// deciding only ties. The sign test belongs to the candidate, not the pair.
pub open spec fn preferred(b: int, c: int, x: Cut) -> bool {
    codes::preferred(Storage::F32, b, c, x)
}

pub open spec fn nearest_candidate(b: int, x: Cut) -> bool {
    codes::nearest_candidate(Storage::F32, b, x)
}

pub open spec fn nearest_defined(x: Cut) -> bool {
    codes::nearest_ok(Storage::F32, x)
}

pub open spec fn nearest(x: Cut) -> int {
    codes::nearest(Storage::F32, x)
}

pub open spec fn castable(x: Cut) -> bool {
    codes::castable(Storage::F32, x)
}

} // verus!
