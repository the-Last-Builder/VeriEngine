//! Advisory scalar observations. These records belong to a specific triple
//! of frames; neither a matching triple nor a valid position proves equality.
use verikernel_model::ir::RegF32;
use verimath_model::opspec::ValueId;
use vstd::prelude::*;

verus! {

/// The ideal F32 result immediately after a defining statement represents
/// a mathematical element at the given rank-one coordinate. A statement
/// position names the top-level definition. On a loop it names a declared
/// carry after the loop, including a zero-trip exit, not a body definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Represents {
    pub statement: u32,
    pub result: RegF32,
    pub value: ValueId,
    pub index: u32,
}

/// In-process envelope. Borrow the complete object bytes instead of storing
/// a generation counter or accepting a caller-supplied digest as identity.
pub struct Hints<'a> {
    pub contract: &'a [u8],
    pub program: &'a [u8],
    pub launch: &'a [u8],
    pub observations: &'a [Represents],
}

} // verus!
