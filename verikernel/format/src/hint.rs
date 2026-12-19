//! Erasable advisory hints bound to exact `(S, P, L)` bytes.
//! Neither matching bytes nor valid positions prove equality or alter
//! `S`, `P`, `L`, obligations, or canonical PTX bytes.
use verikernel_model::ir::{Reg32, RegF32};
use verimath_model::opspec::{Expr, ValueId};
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

/// Static scope for a hint site inside a structured program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HintScope {
    /// Immediately after a top-level statement (including a loop exit).
    TopLevel,
    /// At the header of the counted loop at `loop_statement`, before the test.
    LoopHeader { loop_statement: u32 },
    /// Immediately after `body_statement` inside `loop_statement`.
    LoopBody { loop_statement: u32, body_statement: u32 },
}

/// Coordinate or recurrence slice denoted by a scoped `represents` hint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetSlice {
    /// Point value at one concrete rank-one coordinate.
    Point { index: u32 },
    /// Point value at the active symbolic thread coordinate.
    SymbolicCoord,
    /// Recurrence prefix `[0..iv)` of a `Reduce`/`Fold` `ValueId`.
    RecurrencePrefix { iv: Reg32 },
}

/// Scoped advisory observation mapping a defining statement, register or loop
/// carry at `(statement, scope)` to a symbolic coordinate or recurrence prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopedRepresents {
    pub statement: u32,
    pub scope: HintScope,
    pub result: RegF32,
    pub value: ValueId,
    pub slice: TargetSlice,
}

impl ScopedRepresents {
    pub fn from_represents(r: Represents) -> (out: Self)
        ensures
            out.statement == r.statement,
            out.scope == HintScope::TopLevel,
            out.result == r.result,
            out.value == r.value,
            out.slice == (TargetSlice::Point { index: r.index }),
    {
        Self {
            statement: r.statement,
            scope: HintScope::TopLevel,
            result: r.result,
            value: r.value,
            slice: TargetSlice::Point { index: r.index },
        }
    }
}

/// Advisory producer-consumer link for a shared load or collective site,
/// specifying an affine generation lag `consumer_gen = stride * producer_gen + offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadsFrom {
    pub consumer_statement: u32,
    pub consumer_scope: HintScope,
    pub producer_statement: u32,
    pub producer_scope: HintScope,
    pub generation_stride: i32,
    pub generation_offset: i32,
}

/// Projection of a physical F32 register into the VeriMath language.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Ideal,
    Decoded,
    Bits,
}

/// Input slot binding for a hint-local `VeriMath` `Expr` DAG (`Expr::Scalar { id }`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackBinding {
    /// Physical F32 register at the attached loop header, projected by `projection`.
    Register { reg: RegF32, projection: Projection },
    /// Approved mathematical value from the frozen `OpSpec` graph at the active coordinate.
    SpecValue { value: ValueId },
}

/// Correlated loop-header invariant suggestion expressed purely as a read-only
/// hint-local `verimath_model::opspec::Expr` DAG (no second expression AST).
/// `Expr::Scalar { id }` reads `bindings[id as usize]`; `root` selects the
/// tracked expression (for example `decoded(acc) - y * decoded(mass)` or `decoded(mass) > 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Track<'a> {
    pub loop_statement: u32,
    pub bindings: &'a [TrackBinding],
    pub nodes: &'a [Expr],
    pub root: ValueId,
}

/// In-process envelope. Borrow the complete object bytes instead of storing
/// a generation counter or accepting a caller-supplied digest as identity.
pub struct Hints<'a> {
    pub contract: &'a [u8],
    pub program: &'a [u8],
    pub launch: &'a [u8],
    pub observations: &'a [Represents],
}

/// Extended erasable 3-primitive hint envelope bound to exact `(S, P, L)` bytes.
/// Deleting or replacing `Guidance` never changes `S`, `P`, `L`, obligations,
/// or canonical PTX bytes.
#[derive(Clone, Copy, Debug)]
pub struct Guidance<'a> {
    pub contract: &'a [u8],
    pub program: &'a [u8],
    pub launch: &'a [u8],
    pub observations: &'a [Represents],
    pub scoped: &'a [ScopedRepresents],
    pub reads_from: &'a [ReadsFrom],
    pub tracks: &'a [Track<'a>],
}

impl<'a> Guidance<'a> {
    pub fn from_hints(h: &Hints<'a>) -> (out: Self)
        ensures
            out.contract@ == h.contract@,
            out.program@ == h.program@,
            out.launch@ == h.launch@,
            out.observations@ == h.observations@,
            out.scoped@.len() == 0,
            out.reads_from@.len() == 0,
            out.tracks@.len() == 0,
    {
        Self {
            contract: h.contract,
            program: h.program,
            launch: h.launch,
            observations: h.observations,
            scoped: &[],
            reads_from: &[],
            tracks: &[],
        }
    }
}

} // verus!
