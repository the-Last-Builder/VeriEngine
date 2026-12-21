//! Erasable advisory hints bound to exact `(S, P, L)` bytes and their verified
//! canonical wire codec (`H` v1). Neither matching bytes nor valid positions
//! prove equality or alter `S`, `P`, `L`, obligations, or canonical PTX bytes.
use crate::wire::*;
use verikernel_model::ir::{Reg32, RegF32};
use verimath_model::opspec::{BinaryOp, Expr, ReduceKind, Storage, UnaryOp, ValueId};
use verimath_model::CoreDy;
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

/// Owned representation of one hint-local [`Track`] entry decoded from wire bytes.
#[derive(Debug, PartialEq, Eq)]
pub struct OwnedTrack {
    pub loop_statement: u32,
    pub bindings: Vec<TrackBinding>,
    pub nodes: Vec<Expr>,
    pub root: ValueId,
}

impl OwnedTrack {
    /// Borrow this owned track as a read-only [`Track`] slice view.
    pub fn as_track(&self) -> (out: Track<'_>)
        ensures
            out.loop_statement == self.loop_statement,
            out.bindings@ == self.bindings@,
            out.nodes@ == self.nodes@,
            out.root == self.root,
    {
        Track {
            loop_statement: self.loop_statement,
            bindings: self.bindings.as_slice(),
            nodes: self.nodes.as_slice(),
            root: self.root,
        }
    }
}

/// Erasable 3-primitive advisory hint envelope bound to exact `(S, P, L)` bytes.
/// Borrow the complete object bytes instead of storing a generation counter or
/// accepting a caller-supplied digest as identity. Deleting or replacing `Hints`
/// never changes `S`, `P`, `L`, obligations, or canonical PTX bytes.
#[derive(Clone, Copy, Debug)]
pub struct Hints<'a> {
    pub contract: &'a [u8],
    pub program: &'a [u8],
    pub launch: &'a [u8],
    pub observations: &'a [Represents],
    pub scoped: &'a [ScopedRepresents],
    pub reads_from: &'a [ReadsFrom],
    pub tracks: &'a [Track<'a>],
}

/// Owned representation of a complete 3-primitive [`Hints`] frame decoded from wire bytes.
#[derive(Debug, PartialEq, Eq)]
pub struct OwnedHints {
    pub contract: Vec<u8>,
    pub program: Vec<u8>,
    pub launch: Vec<u8>,
    pub observations: Vec<Represents>,
    pub scoped: Vec<ScopedRepresents>,
    pub reads_from: Vec<ReadsFrom>,
    pub tracks: Vec<OwnedTrack>,
}

impl OwnedHints {
    /// Build slice views for every owned track so [`Self::as_hints`] can borrow them.
    pub fn track_slices(&self) -> (out: Vec<Track<'_>>)
        ensures
            out@.len() == self.tracks@.len(),
            forall|i: int|
                0 <= i < out@.len() ==> {
                    let a = #[trigger] out@[i];
                    let b = self.tracks@[i];
                    a.loop_statement == b.loop_statement && a.bindings@ == b.bindings@ && a.nodes@
                        == b.nodes@ && a.root == b.root
                },
    {
        let mut out: Vec<Track<'_>> = Vec::with_capacity(self.tracks.len());
        let mut i: usize = 0;
        while i < self.tracks.len()
            invariant
                i <= self.tracks@.len(),
                out@.len() == i,
                forall|j: int|
                    0 <= j < i ==> {
                        let a = #[trigger] out@[j];
                        let b = self.tracks@[j];
                        a.loop_statement == b.loop_statement && a.bindings@ == b.bindings@
                            && a.nodes@ == b.nodes@ && a.root == b.root
                    },
            decreases self.tracks.len() - i,
        {
            out.push(self.tracks[i].as_track());
            i += 1;
        }
        out
    }

    /// Borrow a [`Hints`] view using the slice views returned by [`Self::track_slices`].
    pub fn as_hints<'a>(&'a self, tracks: &'a [Track<'a>]) -> (out: Hints<'a>)
        ensures
            out.contract@ == self.contract@,
            out.program@ == self.program@,
            out.launch@ == self.launch@,
            out.observations@ == self.observations@,
            out.scoped@ == self.scoped@,
            out.reads_from@ == self.reads_from@,
            out.tracks@ == tracks@,
    {
        Hints {
            contract: self.contract.as_slice(),
            program: self.program.as_slice(),
            launch: self.launch.as_slice(),
            observations: self.observations.as_slice(),
            scoped: self.scoped.as_slice(),
            reads_from: self.reads_from.as_slice(),
            tracks,
        }
    }
}

// ============================================================================
// Verified canonical hints wire codec ('H' v1)
// ============================================================================
pub open spec fn signed32(v: i32, t: Seq<u8>) -> Seq<u8> {
    word(
        if v < 0 {
            (v + 0x1_0000_0000int) as u32
        } else {
            v as u32
        },
        t,
    )
}

fn put_signed32(out: &mut Vec<u8>, v: i32, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, signed32(v, t), t, true, r.is_ok()),
{
    let bits = if v < 0 {
        (v as i64 + 0x1_0000_0000i64) as u32
    } else {
        v as u32
    };
    put_word(out, bits, Ghost(t))
}

fn get_signed32(s: &[u8]) -> (r: Result<(i32, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == signed32(r->Ok_0.0, r->Ok_0.1@),
        forall|v: i32, t: Seq<u8>| s@ == #[trigger] signed32(v, t) ==> decoded(r, v, t),
{
    let (bits, s) = get_word(s)?;
    let v = if bits <= i32::MAX as u32 {
        bits as i32
    } else {
        (bits as i64 - 0x1_0000_0000i64) as i32
    };
    Ok((v, s))
}

pub open spec fn signed64(v: i64, t: Seq<u8>) -> Seq<u8> {
    wide(
        if v < 0 {
            (v + 0x1_0000_0000_0000_0000int) as u64
        } else {
            v as u64
        },
        t,
    )
}

fn put_signed64(out: &mut Vec<u8>, v: i64, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, signed64(v, t), t, true, r.is_ok()),
{
    let bits = if v < 0 {
        (v as i128 + 0x1_0000_0000_0000_0000i128) as u64
    } else {
        v as u64
    };
    put_wide(out, bits, Ghost(t))
}

fn get_signed64(s: &[u8]) -> (r: Result<(i64, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == signed64(r->Ok_0.0, r->Ok_0.1@),
        forall|v: i64, t: Seq<u8>| s@ == #[trigger] signed64(v, t) ==> decoded(r, v, t),
{
    let (bits, s) = get_wide(s)?;
    let v = if bits <= i64::MAX as u64 {
        bits as i64
    } else {
        (bits as i128 - 0x1_0000_0000_0000_0000i128) as i64
    };
    Ok((v, s))
}

pub const SIGN128: u128 = 0x8000_0000_0000_0000_0000_0000_0000_0000;

pub open spec fn bits128(v: i128) -> u128 {
    if v < 0 {
        (v - i128::MIN + SIGN128) as u128
    } else {
        v as u128
    }
}

#[verifier::opaque]
pub open spec fn mantissa128(v: i128, t: Seq<u8>) -> Seq<u8> {
    let bits = bits128(v);
    wide((bits & 0xffff_ffff_ffff_ffff) as u64, wide((bits >> 64) as u64, t))
}

fn put_mantissa128(out: &mut Vec<u8>, v: i128, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, mantissa128(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(mantissa128);
    }
    let bits = if v < 0 {
        (v - i128::MIN) as u128 + SIGN128
    } else {
        v as u128
    };
    assert((bits >> 64) <= u64::MAX && (bits & 0xffff_ffff_ffff_ffff) <= u64::MAX) by (bit_vector);
    let hi = (bits >> 64) as u64;
    put_wide(out, (bits & 0xffff_ffff_ffff_ffff) as u64, Ghost(wide(hi, t)))?;
    put_wide(out, hi, Ghost(t))
}

fn get_mantissa128(s: &[u8]) -> (r: Result<(i128, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == mantissa128(r->Ok_0.0, r->Ok_0.1@),
        forall|v: i128, t: Seq<u8>| s@ == #[trigger] mantissa128(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(mantissa128);
    }
    let (lo, s) = get_wide(s)?;
    let (hi, s) = get_wide(s)?;
    let bits = (lo as u128) | ((hi as u128) << 64);
    assert forall|x: u128|
        x == (lo as u128) | ((hi as u128) << 64) <==> (x & 0xffff_ffff_ffff_ffff) as u64 == lo && (x
            >> 64) as u64 == hi by {
        assert(x == (lo as u128) | ((hi as u128) << 64) <==> (x & 0xffff_ffff_ffff_ffff) as u64
            == lo && (x >> 64) as u64 == hi) by (bit_vector);
    }
    let v = if bits < SIGN128 {
        bits as i128
    } else {
        (bits - SIGN128) as i128 + i128::MIN
    };
    assert(bits128(v) == bits);
    Ok((v, s))
}

#[verifier::opaque]
pub open spec fn dyadic_bytes(v: CoreDy, t: Seq<u8>) -> Seq<u8> {
    mantissa128(v.m, signed64(v.e, t))
}

fn put_dyadic(out: &mut Vec<u8>, v: CoreDy, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, dyadic_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(dyadic_bytes);
    }
    put_mantissa128(out, v.m, Ghost(signed64(v.e, t)))?;
    put_signed64(out, v.e, Ghost(t))
}

fn get_dyadic(s: &[u8]) -> (r: Result<(CoreDy, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == dyadic_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: CoreDy, t: Seq<u8>| s@ == #[trigger] dyadic_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(dyadic_bytes);
    }
    let (m, s) = get_mantissa128(s)?;
    let (e, s) = get_signed64(s)?;
    Ok((CoreDy { m, e }, s))
}

#[verifier::opaque]
pub open spec fn value_id_bytes(v: ValueId, t: Seq<u8>) -> Seq<u8> {
    word(v.node, word(v.output, t))
}

fn put_value_id(out: &mut Vec<u8>, v: ValueId, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, value_id_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(value_id_bytes);
    }
    put_word(out, v.node, Ghost(word(v.output, t)))?;
    put_word(out, v.output, Ghost(t))
}

fn get_value_id(s: &[u8]) -> (r: Result<(ValueId, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == value_id_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: ValueId, t: Seq<u8>| s@ == #[trigger] value_id_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(value_id_bytes);
    }
    let (node, s) = get_word(s)?;
    let (output, s) = get_word(s)?;
    Ok((ValueId { node, output }, s))
}

#[verifier::opaque]
pub open spec fn storage_bytes(v: Storage, t: Seq<u8>) -> Seq<u8> {
    tag(
        match v {
            Storage::U8 => 0,
            Storage::U16 => 1,
            Storage::U32 => 2,
            Storage::I32 => 3,
            Storage::U64 => 4,
            Storage::F16 => 5,
            Storage::Bf16 => 6,
            Storage::F32 => 7,
            Storage::E4m3 => 8,
            Storage::E5m2 => 9,
            Storage::E2m1x2 => 10,
            Storage::Ue4m3 => 11,
            Storage::Ue8m0 => 12,
        },
        t,
    )
}

fn put_storage(out: &mut Vec<u8>, v: Storage, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, storage_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(storage_bytes);
    }
    let b = match v {
        Storage::U8 => 0,
        Storage::U16 => 1,
        Storage::U32 => 2,
        Storage::I32 => 3,
        Storage::U64 => 4,
        Storage::F16 => 5,
        Storage::Bf16 => 6,
        Storage::F32 => 7,
        Storage::E4m3 => 8,
        Storage::E5m2 => 9,
        Storage::E2m1x2 => 10,
        Storage::Ue4m3 => 11,
        Storage::Ue8m0 => 12,
    };
    put_tag(out, b, Ghost(t))
}

fn get_storage(s: &[u8]) -> (r: Result<(Storage, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == storage_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Storage, t: Seq<u8>| s@ == #[trigger] storage_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(storage_bytes);
    }
    let (b, rest) = get_tag(s)?;
    let v = match b {
        0 => Storage::U8,
        1 => Storage::U16,
        2 => Storage::U32,
        3 => Storage::I32,
        4 => Storage::U64,
        5 => Storage::F16,
        6 => Storage::Bf16,
        7 => Storage::F32,
        8 => Storage::E4m3,
        9 => Storage::E5m2,
        10 => Storage::E2m1x2,
        11 => Storage::Ue4m3,
        12 => Storage::Ue8m0,
        _ => return Err(WireError::InvalidTag),
    };
    Ok((v, rest))
}

#[verifier::opaque]
pub open spec fn unary_bytes(v: UnaryOp, t: Seq<u8>) -> Seq<u8> {
    tag(
        match v {
            UnaryOp::Neg => 0,
            UnaryOp::Abs => 1,
            UnaryOp::Not => 2,
            UnaryOp::ToReal => 3,
            UnaryOp::ToInt => 4,
            UnaryOp::Floor => 5,
            UnaryOp::Sqrt => 6,
            UnaryOp::Exp => 7,
            UnaryOp::Tanh => 8,
            UnaryOp::Silu => 9,
            UnaryOp::Sigmoid => 10,
            UnaryOp::Gelu => 11,
            UnaryOp::Sin => 12,
            UnaryOp::Cos => 13,
            UnaryOp::Log => 14,
            UnaryOp::Rsqrt => 15,
        },
        t,
    )
}

fn put_unary(out: &mut Vec<u8>, v: UnaryOp, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, unary_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(unary_bytes);
    }
    let b = match v {
        UnaryOp::Neg => 0,
        UnaryOp::Abs => 1,
        UnaryOp::Not => 2,
        UnaryOp::ToReal => 3,
        UnaryOp::ToInt => 4,
        UnaryOp::Floor => 5,
        UnaryOp::Sqrt => 6,
        UnaryOp::Exp => 7,
        UnaryOp::Tanh => 8,
        UnaryOp::Silu => 9,
        UnaryOp::Sigmoid => 10,
        UnaryOp::Gelu => 11,
        UnaryOp::Sin => 12,
        UnaryOp::Cos => 13,
        UnaryOp::Log => 14,
        UnaryOp::Rsqrt => 15,
    };
    put_tag(out, b, Ghost(t))
}

fn get_unary(s: &[u8]) -> (r: Result<(UnaryOp, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == unary_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: UnaryOp, t: Seq<u8>| s@ == #[trigger] unary_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(unary_bytes);
    }
    let (b, rest) = get_tag(s)?;
    let v = match b {
        0 => UnaryOp::Neg,
        1 => UnaryOp::Abs,
        2 => UnaryOp::Not,
        3 => UnaryOp::ToReal,
        4 => UnaryOp::ToInt,
        5 => UnaryOp::Floor,
        6 => UnaryOp::Sqrt,
        7 => UnaryOp::Exp,
        8 => UnaryOp::Tanh,
        9 => UnaryOp::Silu,
        10 => UnaryOp::Sigmoid,
        11 => UnaryOp::Gelu,
        12 => UnaryOp::Sin,
        13 => UnaryOp::Cos,
        14 => UnaryOp::Log,
        15 => UnaryOp::Rsqrt,
        _ => return Err(WireError::InvalidTag),
    };
    Ok((v, rest))
}

#[verifier::opaque]
pub open spec fn binary_bytes(v: BinaryOp, t: Seq<u8>) -> Seq<u8> {
    tag(
        match v {
            BinaryOp::Add => 0,
            BinaryOp::Sub => 1,
            BinaryOp::Mul => 2,
            BinaryOp::Div => 3,
            BinaryOp::FloorDiv => 4,
            BinaryOp::Mod => 5,
            BinaryOp::Min => 6,
            BinaryOp::Max => 7,
            BinaryOp::Eq => 8,
            BinaryOp::Ne => 9,
            BinaryOp::Lt => 10,
            BinaryOp::Le => 11,
            BinaryOp::Gt => 12,
            BinaryOp::Ge => 13,
            BinaryOp::And => 14,
            BinaryOp::Or => 15,
        },
        t,
    )
}

fn put_binary(out: &mut Vec<u8>, v: BinaryOp, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, binary_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(binary_bytes);
    }
    let b = match v {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::FloorDiv => 4,
        BinaryOp::Mod => 5,
        BinaryOp::Min => 6,
        BinaryOp::Max => 7,
        BinaryOp::Eq => 8,
        BinaryOp::Ne => 9,
        BinaryOp::Lt => 10,
        BinaryOp::Le => 11,
        BinaryOp::Gt => 12,
        BinaryOp::Ge => 13,
        BinaryOp::And => 14,
        BinaryOp::Or => 15,
    };
    put_tag(out, b, Ghost(t))
}

fn get_binary(s: &[u8]) -> (r: Result<(BinaryOp, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == binary_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: BinaryOp, t: Seq<u8>| s@ == #[trigger] binary_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(binary_bytes);
    }
    let (b, rest) = get_tag(s)?;
    let v = match b {
        0 => BinaryOp::Add,
        1 => BinaryOp::Sub,
        2 => BinaryOp::Mul,
        3 => BinaryOp::Div,
        4 => BinaryOp::FloorDiv,
        5 => BinaryOp::Mod,
        6 => BinaryOp::Min,
        7 => BinaryOp::Max,
        8 => BinaryOp::Eq,
        9 => BinaryOp::Ne,
        10 => BinaryOp::Lt,
        11 => BinaryOp::Le,
        12 => BinaryOp::Gt,
        13 => BinaryOp::Ge,
        14 => BinaryOp::And,
        15 => BinaryOp::Or,
        _ => return Err(WireError::InvalidTag),
    };
    Ok((v, rest))
}

#[verifier::opaque]
pub open spec fn reduce_kind_bytes(v: ReduceKind, t: Seq<u8>) -> Seq<u8> {
    tag(
        match v {
            ReduceKind::Sum => 0,
            ReduceKind::Product => 1,
            ReduceKind::Min => 2,
            ReduceKind::Max => 3,
            ReduceKind::All => 4,
            ReduceKind::Any => 5,
        },
        t,
    )
}

fn put_reduce_kind(out: &mut Vec<u8>, v: ReduceKind, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, reduce_kind_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(reduce_kind_bytes);
    }
    let b = match v {
        ReduceKind::Sum => 0,
        ReduceKind::Product => 1,
        ReduceKind::Min => 2,
        ReduceKind::Max => 3,
        ReduceKind::All => 4,
        ReduceKind::Any => 5,
    };
    put_tag(out, b, Ghost(t))
}

fn get_reduce_kind(s: &[u8]) -> (r: Result<(ReduceKind, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == reduce_kind_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: ReduceKind, t: Seq<u8>|
            s@ == #[trigger] reduce_kind_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(reduce_kind_bytes);
    }
    let (b, rest) = get_tag(s)?;
    let v = match b {
        0 => ReduceKind::Sum,
        1 => ReduceKind::Product,
        2 => ReduceKind::Min,
        3 => ReduceKind::Max,
        4 => ReduceKind::All,
        5 => ReduceKind::Any,
        _ => return Err(WireError::InvalidTag),
    };
    Ok((v, rest))
}

#[verifier::opaque]
pub open spec fn expr_bytes(v: Expr, t: Seq<u8>) -> Seq<u8> {
    match v {
        Expr::BoolLit { bool_val } => tag(0, flag(bool_val, t)),
        Expr::IntLit { int_val } => tag(1, signed64(int_val, t)),
        Expr::RealLit { real_val } => tag(2, dyadic_bytes(real_val, t)),
        Expr::Dim { id } => tag(3, word(id, t)),
        Expr::Scalar { id } => tag(4, word(id, t)),
        Expr::Coord { axis } => tag(5, word(axis, t)),
        Expr::Local { depth } => tag(6, word(depth, t)),
        Expr::Read { buf, index } => tag(7, word(buf, value_id_bytes(index, t))),
        Expr::Length { buf, axis } => tag(8, word(buf, word(axis, t))),
        Expr::If { cond, then_expr, else_expr } => tag(
            9,
            value_id_bytes(cond, value_id_bytes(then_expr, value_id_bytes(else_expr, t))),
        ),
        Expr::Unary { unary_op, arg } => tag(10, unary_bytes(unary_op, value_id_bytes(arg, t))),
        Expr::Binary { binary_op, lhs, rhs } => tag(
            11,
            binary_bytes(binary_op, value_id_bytes(lhs, value_id_bytes(rhs, t))),
        ),
        Expr::Cast { to, arg } => tag(12, storage_bytes(to, value_id_bytes(arg, t))),
        Expr::Quantize { to, arg } => tag(13, storage_bytes(to, value_id_bytes(arg, t))),
        Expr::Decode { from, bits } => tag(14, storage_bytes(from, value_id_bytes(bits, t))),
        Expr::Reduce { kind, lo, hi, body } => tag(
            15,
            reduce_kind_bytes(
                kind,
                value_id_bytes(lo, value_id_bytes(hi, value_id_bytes(body, t))),
            ),
        ),
        Expr::Fold { init, lo, hi, step } => tag(
            16,
            value_id_bytes(init, value_id_bytes(lo, value_id_bytes(hi, value_id_bytes(step, t)))),
        ),
        Expr::Let { value, body } => tag(17, value_id_bytes(value, value_id_bytes(body, t))),
        Expr::At { value, extent, index } => tag(
            18,
            value_id_bytes(value, wide(extent, value_id_bytes(index, t))),
        ),
    }
}

fn put_expr(out: &mut Vec<u8>, v: &Expr, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, expr_bytes(*v, t), t, true, r.is_ok()),
{
    proof {
        reveal(expr_bytes);
    }
    match *v {
        Expr::BoolLit { bool_val } => {
            put_tag(out, 0, Ghost(flag(bool_val, t)))?;
            put_flag(out, bool_val, Ghost(t))
        },
        Expr::IntLit { int_val } => {
            put_tag(out, 1, Ghost(signed64(int_val, t)))?;
            put_signed64(out, int_val, Ghost(t))
        },
        Expr::RealLit { real_val } => {
            put_tag(out, 2, Ghost(dyadic_bytes(real_val, t)))?;
            put_dyadic(out, real_val, Ghost(t))
        },
        Expr::Dim { id } => {
            put_tag(out, 3, Ghost(word(id, t)))?;
            put_word(out, id, Ghost(t))
        },
        Expr::Scalar { id } => {
            put_tag(out, 4, Ghost(word(id, t)))?;
            put_word(out, id, Ghost(t))
        },
        Expr::Coord { axis } => {
            put_tag(out, 5, Ghost(word(axis, t)))?;
            put_word(out, axis, Ghost(t))
        },
        Expr::Local { depth } => {
            put_tag(out, 6, Ghost(word(depth, t)))?;
            put_word(out, depth, Ghost(t))
        },
        Expr::Read { buf, index } => {
            put_tag(out, 7, Ghost(word(buf, value_id_bytes(index, t))))?;
            put_word(out, buf, Ghost(value_id_bytes(index, t)))?;
            put_value_id(out, index, Ghost(t))
        },
        Expr::Length { buf, axis } => {
            put_tag(out, 8, Ghost(word(buf, word(axis, t))))?;
            put_word(out, buf, Ghost(word(axis, t)))?;
            put_word(out, axis, Ghost(t))
        },
        Expr::If { cond, then_expr, else_expr } => {
            let ghost branch = value_id_bytes(then_expr, value_id_bytes(else_expr, t));
            put_tag(out, 9, Ghost(value_id_bytes(cond, branch)))?;
            put_value_id(out, cond, Ghost(branch))?;
            put_value_id(out, then_expr, Ghost(value_id_bytes(else_expr, t)))?;
            put_value_id(out, else_expr, Ghost(t))
        },
        Expr::Unary { unary_op, arg } => {
            put_tag(out, 10, Ghost(unary_bytes(unary_op, value_id_bytes(arg, t))))?;
            put_unary(out, unary_op, Ghost(value_id_bytes(arg, t)))?;
            put_value_id(out, arg, Ghost(t))
        },
        Expr::Binary { binary_op, lhs, rhs } => {
            let ghost args = value_id_bytes(lhs, value_id_bytes(rhs, t));
            put_tag(out, 11, Ghost(binary_bytes(binary_op, args)))?;
            put_binary(out, binary_op, Ghost(args))?;
            put_value_id(out, lhs, Ghost(value_id_bytes(rhs, t)))?;
            put_value_id(out, rhs, Ghost(t))
        },
        Expr::Cast { to, arg } => {
            put_tag(out, 12, Ghost(storage_bytes(to, value_id_bytes(arg, t))))?;
            put_storage(out, to, Ghost(value_id_bytes(arg, t)))?;
            put_value_id(out, arg, Ghost(t))
        },
        Expr::Quantize { to, arg } => {
            put_tag(out, 13, Ghost(storage_bytes(to, value_id_bytes(arg, t))))?;
            put_storage(out, to, Ghost(value_id_bytes(arg, t)))?;
            put_value_id(out, arg, Ghost(t))
        },
        Expr::Decode { from, bits } => {
            put_tag(out, 14, Ghost(storage_bytes(from, value_id_bytes(bits, t))))?;
            put_storage(out, from, Ghost(value_id_bytes(bits, t)))?;
            put_value_id(out, bits, Ghost(t))
        },
        Expr::Reduce { kind, lo, hi, body } => {
            let ghost range = value_id_bytes(lo, value_id_bytes(hi, value_id_bytes(body, t)));
            put_tag(out, 15, Ghost(reduce_kind_bytes(kind, range)))?;
            put_reduce_kind(out, kind, Ghost(range))?;
            put_value_id(out, lo, Ghost(value_id_bytes(hi, value_id_bytes(body, t))))?;
            put_value_id(out, hi, Ghost(value_id_bytes(body, t)))?;
            put_value_id(out, body, Ghost(t))
        },
        Expr::Fold { init, lo, hi, step } => {
            let ghost range = value_id_bytes(lo, value_id_bytes(hi, value_id_bytes(step, t)));
            put_tag(out, 16, Ghost(value_id_bytes(init, range)))?;
            put_value_id(out, init, Ghost(range))?;
            put_value_id(out, lo, Ghost(value_id_bytes(hi, value_id_bytes(step, t))))?;
            put_value_id(out, hi, Ghost(value_id_bytes(step, t)))?;
            put_value_id(out, step, Ghost(t))
        },
        Expr::Let { value, body } => {
            put_tag(out, 17, Ghost(value_id_bytes(value, value_id_bytes(body, t))))?;
            put_value_id(out, value, Ghost(value_id_bytes(body, t)))?;
            put_value_id(out, body, Ghost(t))
        },
        Expr::At { value, extent, index } => {
            let ghost rest = wide(extent, value_id_bytes(index, t));
            put_tag(out, 18, Ghost(value_id_bytes(value, rest)))?;
            put_value_id(out, value, Ghost(rest))?;
            put_wide(out, extent, Ghost(value_id_bytes(index, t)))?;
            put_value_id(out, index, Ghost(t))
        },
    }
}

fn get_expr(s: &[u8]) -> (r: Result<(Expr, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == expr_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Expr, t: Seq<u8>| s@ == #[trigger] expr_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(expr_bytes);
    }
    let (b, s) = get_tag(s)?;
    match b {
        0 => {
            let (bool_val, s) = get_flag(s)?;
            Ok((Expr::BoolLit { bool_val }, s))
        },
        1 => {
            let (int_val, s) = get_signed64(s)?;
            Ok((Expr::IntLit { int_val }, s))
        },
        2 => {
            let (real_val, s) = get_dyadic(s)?;
            Ok((Expr::RealLit { real_val }, s))
        },
        3 => {
            let (id, s) = get_word(s)?;
            Ok((Expr::Dim { id }, s))
        },
        4 => {
            let (id, s) = get_word(s)?;
            Ok((Expr::Scalar { id }, s))
        },
        5 => {
            let (axis, s) = get_word(s)?;
            Ok((Expr::Coord { axis }, s))
        },
        6 => {
            let (depth, s) = get_word(s)?;
            Ok((Expr::Local { depth }, s))
        },
        7 => {
            let (buf, s) = get_word(s)?;
            let (index, s) = get_value_id(s)?;
            Ok((Expr::Read { buf, index }, s))
        },
        8 => {
            let (buf, s) = get_word(s)?;
            let (axis, s) = get_word(s)?;
            Ok((Expr::Length { buf, axis }, s))
        },
        9 => {
            let (cond, s) = get_value_id(s)?;
            let (then_expr, s) = get_value_id(s)?;
            let (else_expr, s) = get_value_id(s)?;
            Ok((Expr::If { cond, then_expr, else_expr }, s))
        },
        10 => {
            let (unary_op, s) = get_unary(s)?;
            let (arg, s) = get_value_id(s)?;
            Ok((Expr::Unary { unary_op, arg }, s))
        },
        11 => {
            let (binary_op, s) = get_binary(s)?;
            let (lhs, s) = get_value_id(s)?;
            let (rhs, s) = get_value_id(s)?;
            Ok((Expr::Binary { binary_op, lhs, rhs }, s))
        },
        12 => {
            let (to, s) = get_storage(s)?;
            let (arg, s) = get_value_id(s)?;
            Ok((Expr::Cast { to, arg }, s))
        },
        13 => {
            let (to, s) = get_storage(s)?;
            let (arg, s) = get_value_id(s)?;
            Ok((Expr::Quantize { to, arg }, s))
        },
        14 => {
            let (from, s) = get_storage(s)?;
            let (bits, s) = get_value_id(s)?;
            Ok((Expr::Decode { from, bits }, s))
        },
        15 => {
            let (kind, s) = get_reduce_kind(s)?;
            let (lo, s) = get_value_id(s)?;
            let (hi, s) = get_value_id(s)?;
            let (body, s) = get_value_id(s)?;
            Ok((Expr::Reduce { kind, lo, hi, body }, s))
        },
        16 => {
            let (init, s) = get_value_id(s)?;
            let (lo, s) = get_value_id(s)?;
            let (hi, s) = get_value_id(s)?;
            let (step, s) = get_value_id(s)?;
            Ok((Expr::Fold { init, lo, hi, step }, s))
        },
        17 => {
            let (value, s) = get_value_id(s)?;
            let (body, s) = get_value_id(s)?;
            Ok((Expr::Let { value, body }, s))
        },
        18 => {
            let (value, s) = get_value_id(s)?;
            let (extent, s) = get_wide(s)?;
            let (index, s) = get_value_id(s)?;
            Ok((Expr::At { value, extent, index }, s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

#[verifier::opaque]
pub open spec fn hint_scope_bytes(v: HintScope, t: Seq<u8>) -> Seq<u8> {
    match v {
        HintScope::TopLevel => tag(0, t),
        HintScope::LoopHeader { loop_statement } => tag(1, word(loop_statement, t)),
        HintScope::LoopBody { loop_statement, body_statement } => tag(
            2,
            word(loop_statement, word(body_statement, t)),
        ),
    }
}

fn put_hint_scope(out: &mut Vec<u8>, v: HintScope, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, hint_scope_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(hint_scope_bytes);
    }
    match v {
        HintScope::TopLevel => put_tag(out, 0, Ghost(t)),
        HintScope::LoopHeader { loop_statement } => {
            put_tag(out, 1, Ghost(word(loop_statement, t)))?;
            put_word(out, loop_statement, Ghost(t))
        },
        HintScope::LoopBody { loop_statement, body_statement } => {
            put_tag(out, 2, Ghost(word(loop_statement, word(body_statement, t))))?;
            put_word(out, loop_statement, Ghost(word(body_statement, t)))?;
            put_word(out, body_statement, Ghost(t))
        },
    }
}

fn get_hint_scope(s: &[u8]) -> (r: Result<(HintScope, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == hint_scope_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: HintScope, t: Seq<u8>|
            s@ == #[trigger] hint_scope_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(hint_scope_bytes);
    }
    let (b, s) = get_tag(s)?;
    match b {
        0 => Ok((HintScope::TopLevel, s)),
        1 => {
            let (loop_statement, s) = get_word(s)?;
            Ok((HintScope::LoopHeader { loop_statement }, s))
        },
        2 => {
            let (loop_statement, s) = get_word(s)?;
            let (body_statement, s) = get_word(s)?;
            Ok((HintScope::LoopBody { loop_statement, body_statement }, s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

#[verifier::opaque]
pub open spec fn target_slice_bytes(v: TargetSlice, t: Seq<u8>) -> Seq<u8> {
    match v {
        TargetSlice::Point { index } => tag(0, word(index, t)),
        TargetSlice::SymbolicCoord => tag(1, t),
        TargetSlice::RecurrencePrefix { iv } => tag(2, word(iv.id, t)),
    }
}

fn put_target_slice(out: &mut Vec<u8>, v: TargetSlice, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, target_slice_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(target_slice_bytes);
    }
    match v {
        TargetSlice::Point { index } => {
            put_tag(out, 0, Ghost(word(index, t)))?;
            put_word(out, index, Ghost(t))
        },
        TargetSlice::SymbolicCoord => put_tag(out, 1, Ghost(t)),
        TargetSlice::RecurrencePrefix { iv } => {
            put_tag(out, 2, Ghost(word(iv.id, t)))?;
            put_word(out, iv.id, Ghost(t))
        },
    }
}

fn get_target_slice(s: &[u8]) -> (r: Result<(TargetSlice, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == target_slice_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: TargetSlice, t: Seq<u8>|
            s@ == #[trigger] target_slice_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(target_slice_bytes);
    }
    let (b, s) = get_tag(s)?;
    match b {
        0 => {
            let (index, s) = get_word(s)?;
            Ok((TargetSlice::Point { index }, s))
        },
        1 => Ok((TargetSlice::SymbolicCoord, s)),
        2 => {
            let (id, s) = get_word(s)?;
            Ok((TargetSlice::RecurrencePrefix { iv: Reg32 { id } }, s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

#[verifier::opaque]
pub open spec fn projection_bytes(v: Projection, t: Seq<u8>) -> Seq<u8> {
    tag(
        match v {
            Projection::Ideal => 0,
            Projection::Decoded => 1,
            Projection::Bits => 2,
        },
        t,
    )
}

fn put_projection(out: &mut Vec<u8>, v: Projection, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, projection_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(projection_bytes);
    }
    let b = match v {
        Projection::Ideal => 0,
        Projection::Decoded => 1,
        Projection::Bits => 2,
    };
    put_tag(out, b, Ghost(t))
}

fn get_projection(s: &[u8]) -> (r: Result<(Projection, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == projection_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Projection, t: Seq<u8>|
            s@ == #[trigger] projection_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(projection_bytes);
    }
    let (b, s) = get_tag(s)?;
    let v = match b {
        0 => Projection::Ideal,
        1 => Projection::Decoded,
        2 => Projection::Bits,
        _ => return Err(WireError::InvalidTag),
    };
    Ok((v, s))
}

#[verifier::opaque]
pub open spec fn represents_bytes(v: Represents, t: Seq<u8>) -> Seq<u8> {
    word(v.statement, word(v.result.id, value_id_bytes(v.value, word(v.index, t))))
}

fn put_represents(out: &mut Vec<u8>, v: Represents, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, represents_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(represents_bytes);
    }
    let ghost tail1 = word(v.index, t);
    let ghost tail2 = value_id_bytes(v.value, tail1);
    let ghost tail3 = word(v.result.id, tail2);
    put_word(out, v.statement, Ghost(tail3))?;
    put_word(out, v.result.id, Ghost(tail2))?;
    put_value_id(out, v.value, Ghost(tail1))?;
    put_word(out, v.index, Ghost(t))
}

fn get_represents(s: &[u8]) -> (r: Result<(Represents, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == represents_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Represents, t: Seq<u8>|
            s@ == #[trigger] represents_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(represents_bytes);
    }
    let (statement, s) = get_word(s)?;
    let (reg_id, s) = get_word(s)?;
    let (value, s) = get_value_id(s)?;
    let (index, s) = get_word(s)?;
    Ok((Represents { statement, result: RegF32 { id: reg_id }, value, index }, s))
}

#[verifier::opaque]
pub open spec fn scoped_represents_bytes(v: ScopedRepresents, t: Seq<u8>) -> Seq<u8> {
    word(
        v.statement,
        hint_scope_bytes(
            v.scope,
            word(v.result.id, value_id_bytes(v.value, target_slice_bytes(v.slice, t))),
        ),
    )
}

fn put_scoped_represents(out: &mut Vec<u8>, v: ScopedRepresents, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, scoped_represents_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(scoped_represents_bytes);
    }
    let ghost tail1 = target_slice_bytes(v.slice, t);
    let ghost tail2 = value_id_bytes(v.value, tail1);
    let ghost tail3 = word(v.result.id, tail2);
    let ghost tail4 = hint_scope_bytes(v.scope, tail3);
    put_word(out, v.statement, Ghost(tail4))?;
    put_hint_scope(out, v.scope, Ghost(tail3))?;
    put_word(out, v.result.id, Ghost(tail2))?;
    put_value_id(out, v.value, Ghost(tail1))?;
    put_target_slice(out, v.slice, Ghost(t))
}

fn get_scoped_represents(s: &[u8]) -> (r: Result<(ScopedRepresents, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == scoped_represents_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: ScopedRepresents, t: Seq<u8>|
            s@ == #[trigger] scoped_represents_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(scoped_represents_bytes);
    }
    let (statement, s) = get_word(s)?;
    let (scope, s) = get_hint_scope(s)?;
    let (reg_id, s) = get_word(s)?;
    let (value, s) = get_value_id(s)?;
    let (slice, s) = get_target_slice(s)?;
    Ok((ScopedRepresents { statement, scope, result: RegF32 { id: reg_id }, value, slice }, s))
}

#[verifier::opaque]
pub open spec fn reads_from_bytes(v: ReadsFrom, t: Seq<u8>) -> Seq<u8> {
    word(
        v.consumer_statement,
        hint_scope_bytes(
            v.consumer_scope,
            word(
                v.producer_statement,
                hint_scope_bytes(
                    v.producer_scope,
                    signed32(v.generation_stride, signed32(v.generation_offset, t)),
                ),
            ),
        ),
    )
}

fn put_reads_from(out: &mut Vec<u8>, v: ReadsFrom, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, reads_from_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(reads_from_bytes);
    }
    let ghost tail1 = signed32(v.generation_offset, t);
    let ghost tail2 = signed32(v.generation_stride, tail1);
    let ghost tail3 = hint_scope_bytes(v.producer_scope, tail2);
    let ghost tail4 = word(v.producer_statement, tail3);
    let ghost tail5 = hint_scope_bytes(v.consumer_scope, tail4);
    put_word(out, v.consumer_statement, Ghost(tail5))?;
    put_hint_scope(out, v.consumer_scope, Ghost(tail4))?;
    put_word(out, v.producer_statement, Ghost(tail3))?;
    put_hint_scope(out, v.producer_scope, Ghost(tail2))?;
    put_signed32(out, v.generation_stride, Ghost(tail1))?;
    put_signed32(out, v.generation_offset, Ghost(t))
}

fn get_reads_from(s: &[u8]) -> (r: Result<(ReadsFrom, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == reads_from_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: ReadsFrom, t: Seq<u8>|
            s@ == #[trigger] reads_from_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(reads_from_bytes);
    }
    let (consumer_statement, s) = get_word(s)?;
    let (consumer_scope, s) = get_hint_scope(s)?;
    let (producer_statement, s) = get_word(s)?;
    let (producer_scope, s) = get_hint_scope(s)?;
    let (generation_stride, s) = get_signed32(s)?;
    let (generation_offset, s) = get_signed32(s)?;
    Ok(
        (
            ReadsFrom {
                consumer_statement,
                consumer_scope,
                producer_statement,
                producer_scope,
                generation_stride,
                generation_offset,
            },
            s,
        ),
    )
}

#[verifier::opaque]
pub open spec fn track_binding_bytes(v: TrackBinding, t: Seq<u8>) -> Seq<u8> {
    match v {
        TrackBinding::Register { reg, projection } => tag(
            0,
            word(reg.id, projection_bytes(projection, t)),
        ),
        TrackBinding::SpecValue { value } => tag(1, value_id_bytes(value, t)),
    }
}

fn put_track_binding(out: &mut Vec<u8>, v: TrackBinding, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, track_binding_bytes(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(track_binding_bytes);
    }
    match v {
        TrackBinding::Register { reg, projection } => {
            put_tag(out, 0, Ghost(word(reg.id, projection_bytes(projection, t))))?;
            put_word(out, reg.id, Ghost(projection_bytes(projection, t)))?;
            put_projection(out, projection, Ghost(t))
        },
        TrackBinding::SpecValue { value } => {
            put_tag(out, 1, Ghost(value_id_bytes(value, t)))?;
            put_value_id(out, value, Ghost(t))
        },
    }
}

fn get_track_binding(s: &[u8]) -> (r: Result<(TrackBinding, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == track_binding_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: TrackBinding, t: Seq<u8>|
            s@ == #[trigger] track_binding_bytes(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(track_binding_bytes);
    }
    let (b, s) = get_tag(s)?;
    match b {
        0 => {
            let (id, s) = get_word(s)?;
            let (projection, s) = get_projection(s)?;
            Ok((TrackBinding::Register { reg: RegF32 { id }, projection }, s))
        },
        1 => {
            let (value, s) = get_value_id(s)?;
            Ok((TrackBinding::SpecValue { value }, s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

pub type HintItemEncoding<T> = spec_fn(T, Seq<u8>) -> Seq<u8>;

#[verifier::opaque]
pub open spec fn hint_table<T>(v: Seq<T>, f: HintItemEncoding<T>, t: Seq<u8>) -> Seq<u8> {
    word(v.len() as u32, items(v, f, t))
}

fn get_hint_table<'a, T, F: Fn(&'a [u8]) -> Result<(T, &'a [u8]), WireError>>(
    s: &'a [u8],
    get: F,
    Ghost(f): Ghost<HintItemEncoding<T>>,
) -> (r: Result<(Vec<T>, &'a [u8]), WireError>)
    requires
        forall|b: &'a [u8]| get.requires((b,)),
        forall|b: &'a [u8], r: Result<(T, &'a [u8]), WireError>| #[trigger]
            get.ensures((b,), r) ==> {
                &&& r is Ok ==> b@ == f(r->Ok_0.0, r->Ok_0.1@)
                &&& forall|x: T, t: Seq<u8>| b@ == #[trigger] f(x, t) ==> decoded(r, x, t)
            },
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == hint_table(r->Ok_0.0@, f, r->Ok_0.1@),
        forall|v: Seq<T>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] hint_table(v, f, t) ==> r is Ok && v
                == r->Ok_0.0@ && r->Ok_0.1@ == t,
{
    proof {
        reveal(hint_table);
    }
    let (n, body) = get_count(s)?;
    let mut rest = body;
    let mut out = Vec::<T>::new();
    assert forall|v: Seq<T>| #[trigger] v.skip(0) == v by {
        assert(v.skip(0) =~= v);
    }
    while out.len() < n
        invariant
            forall|b: &'a [u8]| get.requires((b,)),
            forall|b: &'a [u8], r: Result<(T, &'a [u8]), WireError>| #[trigger]
                get.ensures((b,), r) ==> {
                    &&& r is Ok ==> b@ == f(r->Ok_0.0, r->Ok_0.1@)
                    &&& forall|x: T, t: Seq<u8>| b@ == #[trigger] f(x, t) ==> decoded(r, x, t)
                },
            out@.len() <= n <= MAX_BYTES,
            s@ == word(n as u32, body@),
            body@ == items(out@, f, rest@),
            forall|v: Seq<T>, t: Seq<u8>|
                v.len() <= MAX_BYTES && s@ == #[trigger] hint_table(v, f, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> v[j] == out@[j]
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<T>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] hint_table(v, f, t) implies rest@ == f(
            v[prev.len() as int],
            items(v.skip(prev.len() as int + 1), f, t),
        ) by {
            next_item(v, prev.len() as int, f, t);
        }
        let (x, tail) = get(rest)?;
        proof {
            push_item(prev, x, f, tail@);
        }
        out.push(x);
        rest = tail;
    }
    assert forall|v: Seq<T>, t: Seq<u8>|
        v.len() <= MAX_BYTES && s@ == #[trigger] hint_table(v, f, t) implies v == out@ && rest@
        == t by {
        assert(v =~= out@);
    }
    Ok((out, rest))
}

pub open spec fn track_bindings_bytes(v: Seq<TrackBinding>, t: Seq<u8>) -> Seq<u8> {
    hint_table(v, |x: TrackBinding, t: Seq<u8>| track_binding_bytes(x, t), t)
}

fn put_track_bindings(out: &mut Vec<u8>, v: &[TrackBinding], Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            track_bindings_bytes(v@, t),
            t,
            v@.len() <= MAX_BYTES,
            r.is_ok(),
        ),
{
    proof {
        reveal(hint_table);
    }
    let ghost f = |x: TrackBinding, t: Seq<u8>| track_binding_bytes(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: TrackBinding, t: Seq<u8>| track_binding_bytes(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + track_bindings_bytes(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_track_binding(out, v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

fn get_track_bindings(s: &[u8]) -> (r: Result<(Vec<TrackBinding>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == track_bindings_bytes(
            r->Ok_0.0@,
            r->Ok_0.1@,
        ),
        forall|v: Seq<TrackBinding>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] track_bindings_bytes(v, t) ==> r is Ok && v
                == r->Ok_0.0@ && r->Ok_0.1@ == t,
{
    get_hint_table(
        s,
        get_track_binding,
        Ghost(|x: TrackBinding, t: Seq<u8>| track_binding_bytes(x, t)),
    )
}

pub open spec fn track_nodes_bytes(v: Seq<Expr>, t: Seq<u8>) -> Seq<u8> {
    hint_table(v, |x: Expr, t: Seq<u8>| expr_bytes(x, t), t)
}

fn put_track_nodes(out: &mut Vec<u8>, v: &[Expr], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(
            old(out)@,
            final(out)@,
            track_nodes_bytes(v@, t),
            t,
            v@.len() <= MAX_BYTES,
            r.is_ok(),
        ),
{
    proof {
        reveal(hint_table);
    }
    let ghost f = |x: Expr, t: Seq<u8>| expr_bytes(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: Expr, t: Seq<u8>| expr_bytes(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + track_nodes_bytes(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_expr(out, &v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

fn get_track_nodes(s: &[u8]) -> (r: Result<(Vec<Expr>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == track_nodes_bytes(
            r->Ok_0.0@,
            r->Ok_0.1@,
        ),
        forall|v: Seq<Expr>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] track_nodes_bytes(v, t) ==> r is Ok && v
                == r->Ok_0.0@ && r->Ok_0.1@ == t,
{
    get_hint_table(s, get_expr, Ghost(|x: Expr, t: Seq<u8>| expr_bytes(x, t)))
}

pub open spec fn same_track(a: OwnedTrack, b: OwnedTrack) -> bool {
    a.loop_statement == b.loop_statement && a.bindings@ == b.bindings@ && a.nodes@ == b.nodes@
        && a.root == b.root
}

pub open spec fn valid_owned_track(v: OwnedTrack) -> bool {
    v.bindings@.len() <= MAX_BYTES && v.nodes@.len() <= MAX_BYTES
}

pub open spec fn valid_track(v: Track) -> bool {
    v.bindings@.len() <= MAX_BYTES && v.nodes@.len() <= MAX_BYTES
}

#[verifier::opaque]
pub open spec fn track_fields_bytes(
    loop_statement: u32,
    bindings: Seq<TrackBinding>,
    nodes: Seq<Expr>,
    root: ValueId,
    t: Seq<u8>,
) -> Seq<u8> {
    word(
        loop_statement,
        track_bindings_bytes(bindings, track_nodes_bytes(nodes, value_id_bytes(root, t))),
    )
}

pub open spec fn owned_track_bytes(v: OwnedTrack, t: Seq<u8>) -> Seq<u8> {
    track_fields_bytes(v.loop_statement, v.bindings@, v.nodes@, v.root, t)
}

pub open spec fn track_bytes(v: Track, t: Seq<u8>) -> Seq<u8> {
    track_fields_bytes(v.loop_statement, v.bindings@, v.nodes@, v.root, t)
}

fn put_track(out: &mut Vec<u8>, v: &Track<'_>, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, track_bytes(*v, t), t, valid_track(*v), r.is_ok()),
{
    proof {
        reveal(track_fields_bytes);
    }
    let ghost tail1 = value_id_bytes(v.root, t);
    let ghost tail2 = track_nodes_bytes(v.nodes@, tail1);
    let ghost tail3 = track_bindings_bytes(v.bindings@, tail2);
    if v.bindings.len() > MAX_BYTES || v.nodes.len() > MAX_BYTES {
        return Err(WireError::Capacity);
    }
    put_word(out, v.loop_statement, Ghost(tail3))?;
    put_track_bindings(out, v.bindings, Ghost(tail2))?;
    put_track_nodes(out, v.nodes, Ghost(tail1))?;
    put_value_id(out, v.root, Ghost(t))
}

fn get_owned_track(s: &[u8]) -> (r: Result<(OwnedTrack, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_owned_track(r->Ok_0.0) && s@ == owned_track_bytes(r->Ok_0.0, r->Ok_0.1@),
        forall|v: OwnedTrack, t: Seq<u8>|
            valid_owned_track(v) && s@ == #[trigger] owned_track_bytes(v, t) ==> r is Ok
                && same_track(v, r->Ok_0.0) && r->Ok_0.1@ == t,
{
    proof {
        reveal(track_fields_bytes);
    }
    let (loop_statement, s) = get_word(s)?;
    let (bindings, s) = get_track_bindings(s)?;
    let (nodes, s) = get_track_nodes(s)?;
    let (root, s) = get_value_id(s)?;
    Ok((OwnedTrack { loop_statement, bindings, nodes, root }, s))
}

pub open spec fn valid_owned_tracks(v: Seq<OwnedTrack>) -> bool {
    v.len() <= MAX_BYTES && forall|i: int| 0 <= i < v.len() ==> valid_owned_track(#[trigger] v[i])
}

pub open spec fn valid_tracks(v: Seq<Track>) -> bool {
    v.len() <= MAX_BYTES && forall|i: int| 0 <= i < v.len() ==> valid_track(#[trigger] v[i])
}

pub open spec fn same_tracks(a: Seq<OwnedTrack>, b: Seq<OwnedTrack>) -> bool {
    a.len() == b.len() && forall|i: int| 0 <= i < a.len() ==> same_track(#[trigger] a[i], b[i])
}

pub open spec fn owned_tracks_bytes(v: Seq<OwnedTrack>, t: Seq<u8>) -> Seq<u8> {
    hint_table(v, |x: OwnedTrack, t: Seq<u8>| owned_track_bytes(x, t), t)
}

pub open spec fn tracks_bytes(v: Seq<Track>, t: Seq<u8>) -> Seq<u8> {
    hint_table(v, |x: Track, t: Seq<u8>| track_bytes(x, t), t)
}

pub open spec fn observations_bytes(v: Seq<Represents>, t: Seq<u8>) -> Seq<u8> {
    hint_table(v, |x: Represents, t: Seq<u8>| represents_bytes(x, t), t)
}

pub open spec fn scoped_bytes(v: Seq<ScopedRepresents>, t: Seq<u8>) -> Seq<u8> {
    hint_table(v, |x: ScopedRepresents, t: Seq<u8>| scoped_represents_bytes(x, t), t)
}

pub open spec fn reads_froms_bytes(v: Seq<ReadsFrom>, t: Seq<u8>) -> Seq<u8> {
    hint_table(v, |x: ReadsFrom, t: Seq<u8>| reads_from_bytes(x, t), t)
}

fn put_observations(out: &mut Vec<u8>, v: &[Represents], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(
            old(out)@,
            final(out)@,
            observations_bytes(v@, t),
            t,
            v@.len() <= MAX_BYTES,
            r.is_ok(),
        ),
{
    proof {
        reveal(hint_table);
    }
    let ghost f = |x: Represents, t: Seq<u8>| represents_bytes(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: Represents, t: Seq<u8>| represents_bytes(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + observations_bytes(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_represents(out, v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

fn get_observations(s: &[u8]) -> (r: Result<(Vec<Represents>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == observations_bytes(
            r->Ok_0.0@,
            r->Ok_0.1@,
        ),
        forall|v: Seq<Represents>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] observations_bytes(v, t) ==> r is Ok && v
                == r->Ok_0.0@ && r->Ok_0.1@ == t,
{
    get_hint_table(s, get_represents, Ghost(|x: Represents, t: Seq<u8>| represents_bytes(x, t)))
}

fn put_scoped_table(out: &mut Vec<u8>, v: &[ScopedRepresents], Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, scoped_bytes(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(hint_table);
    }
    let ghost f = |x: ScopedRepresents, t: Seq<u8>| scoped_represents_bytes(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: ScopedRepresents, t: Seq<u8>| scoped_represents_bytes(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + scoped_bytes(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_scoped_represents(out, v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

fn get_scoped_table(s: &[u8]) -> (r: Result<(Vec<ScopedRepresents>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == scoped_bytes(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<ScopedRepresents>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] scoped_bytes(v, t) ==> r is Ok && v
                == r->Ok_0.0@ && r->Ok_0.1@ == t,
{
    get_hint_table(
        s,
        get_scoped_represents,
        Ghost(|x: ScopedRepresents, t: Seq<u8>| scoped_represents_bytes(x, t)),
    )
}

fn put_reads_froms(out: &mut Vec<u8>, v: &[ReadsFrom], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(
            old(out)@,
            final(out)@,
            reads_froms_bytes(v@, t),
            t,
            v@.len() <= MAX_BYTES,
            r.is_ok(),
        ),
{
    proof {
        reveal(hint_table);
    }
    let ghost f = |x: ReadsFrom, t: Seq<u8>| reads_from_bytes(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: ReadsFrom, t: Seq<u8>| reads_from_bytes(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + reads_froms_bytes(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_reads_from(out, v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

fn get_reads_froms(s: &[u8]) -> (r: Result<(Vec<ReadsFrom>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == reads_froms_bytes(
            r->Ok_0.0@,
            r->Ok_0.1@,
        ),
        forall|v: Seq<ReadsFrom>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] reads_froms_bytes(v, t) ==> r is Ok && v
                == r->Ok_0.0@ && r->Ok_0.1@ == t,
{
    get_hint_table(s, get_reads_from, Ghost(|x: ReadsFrom, t: Seq<u8>| reads_from_bytes(x, t)))
}

fn put_tracks(out: &mut Vec<u8>, v: &[Track<'_>], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, tracks_bytes(v@, t), t, valid_tracks(v@), r.is_ok()),
{
    proof {
        reveal(hint_table);
    }
    let ghost f = |x: Track, t: Seq<u8>| track_bytes(x, t);
    let mut j = 0;
    while j < v.len()
        invariant
            j <= v.len(),
            forall|k: int| 0 <= k < j ==> valid_track(#[trigger] v@[k]),
        decreases v.len() - j,
    {
        if v[j].bindings.len() > MAX_BYTES || v[j].nodes.len() > MAX_BYTES {
            return Err(WireError::Capacity);
        }
        j += 1;
    }
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: Track, t: Seq<u8>| track_bytes(x, t)),
            i <= v.len() <= MAX_BYTES,
            valid_tracks(v@),
            out@.len() <= MAX_BYTES,
            old(out)@ + tracks_bytes(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_track(out, &v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

fn get_owned_tracks(s: &[u8]) -> (r: Result<(Vec<OwnedTrack>, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_owned_tracks(r->Ok_0.0@) && s@ == owned_tracks_bytes(
            r->Ok_0.0@,
            r->Ok_0.1@,
        ),
        forall|v: Seq<OwnedTrack>, t: Seq<u8>|
            valid_owned_tracks(v) && s@ == #[trigger] owned_tracks_bytes(v, t) ==> r is Ok
                && same_tracks(v, r->Ok_0.0@) && r->Ok_0.1@ == t,
{
    proof {
        reveal(hint_table);
    }
    let ghost f = |x: OwnedTrack, t: Seq<u8>| owned_track_bytes(x, t);
    let (n, body) = get_count(s)?;
    let mut rest = body;
    let mut out = Vec::<OwnedTrack>::new();
    assert forall|v: Seq<OwnedTrack>| #[trigger] v.skip(0) == v by {
        assert(v.skip(0) =~= v);
    }
    while out.len() < n
        invariant
            f == (|x: OwnedTrack, t: Seq<u8>| owned_track_bytes(x, t)),
            out@.len() <= n <= MAX_BYTES,
            forall|j: int| 0 <= j < out@.len() ==> valid_owned_track(#[trigger] out@[j]),
            s@ == word(n as u32, body@),
            body@ == items(out@, f, rest@),
            forall|v: Seq<OwnedTrack>, t: Seq<u8>|
                valid_owned_tracks(v) && s@ == #[trigger] owned_tracks_bytes(v, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> same_track(v[j], #[trigger] out@[j])
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<OwnedTrack>, t: Seq<u8>|
            valid_owned_tracks(v) && s@ == #[trigger] owned_tracks_bytes(v, t) implies rest@
            == owned_track_bytes(v[prev.len() as int], items(v.skip(prev.len() as int + 1), f, t))
            && valid_owned_track(v[prev.len() as int]) by {
            next_item(v, prev.len() as int, f, t);
        }
        let (x, tail) = get_owned_track(rest)?;
        proof {
            push_item(prev, x, f, tail@);
        }
        out.push(x);
        rest = tail;
    }
    Ok((out, rest))
}

/// Kind `'H'`, version `1`. Canonical framing for a borrowed [`Hints`] envelope.
pub open spec fn hints_bytes(h: Hints) -> Seq<u8> {
    let tr = tracks_bytes(h.tracks@, seq![]);
    let rf = reads_froms_bytes(h.reads_from@, tr);
    let sc = scoped_bytes(h.scoped@, rf);
    let obs = observations_bytes(h.observations@, sc);
    let body = blob(h.contract@, blob(h.program@, blob(h.launch@, obs)));
    tag(b'H', tag(1, body))
}

/// Kind `'H'`, version `1`. Canonical framing for an [`OwnedHints`] value.
pub open spec fn owned_hints_bytes(v: OwnedHints) -> Seq<u8> {
    let tr = owned_tracks_bytes(v.tracks@, seq![]);
    let rf = reads_froms_bytes(v.reads_from@, tr);
    let sc = scoped_bytes(v.scoped@, rf);
    let obs = observations_bytes(v.observations@, sc);
    let body = blob(v.contract@, blob(v.program@, blob(v.launch@, obs)));
    tag(b'H', tag(1, body))
}

pub open spec fn hints_capacity(h: Hints) -> bool {
    &&& h.contract@.len() <= MAX_BYTES
    &&& h.program@.len() <= MAX_BYTES
    &&& h.launch@.len() <= MAX_BYTES
    &&& h.observations@.len() <= MAX_BYTES
    &&& h.scoped@.len() <= MAX_BYTES
    &&& h.reads_from@.len() <= MAX_BYTES
    &&& valid_tracks(h.tracks@)
    &&& hints_bytes(h).len() <= MAX_BYTES
}

pub open spec fn owned_hints_capacity(v: OwnedHints) -> bool {
    &&& v.contract@.len() <= MAX_BYTES
    &&& v.program@.len() <= MAX_BYTES
    &&& v.launch@.len() <= MAX_BYTES
    &&& v.observations@.len() <= MAX_BYTES
    &&& v.scoped@.len() <= MAX_BYTES
    &&& v.reads_from@.len() <= MAX_BYTES
    &&& valid_owned_tracks(v.tracks@)
    &&& owned_hints_bytes(v).len() <= MAX_BYTES
}

pub open spec fn canonical_hints(v: OwnedHints, bytes: Seq<u8>) -> bool {
    owned_hints_capacity(v) && bytes == owned_hints_bytes(v)
}

pub open spec fn same_hints(a: OwnedHints, b: OwnedHints) -> bool {
    &&& a.contract@ == b.contract@
    &&& a.program@ == b.program@
    &&& a.launch@ == b.launch@
    &&& a.observations@ == b.observations@
    &&& a.scoped@ == b.scoped@
    &&& a.reads_from@ == b.reads_from@
    &&& same_tracks(a.tracks@, b.tracks@)
}

proof fn lemma_tracks_items_eq(a: Seq<Track>, b: Seq<OwnedTrack>, t: Seq<u8>)
    requires
        a.len() == b.len(),
        forall|i: int|
            0 <= i < a.len() ==> {
                let x = #[trigger] a[i];
                let y = b[i];
                x.loop_statement == y.loop_statement && x.bindings@ == y.bindings@ && x.nodes@
                    == y.nodes@ && x.root == y.root
            },
    ensures
        items(a, |x: Track, s: Seq<u8>| track_bytes(x, s), t) == items(
            b,
            |y: OwnedTrack, s: Seq<u8>| owned_track_bytes(y, s),
            t,
        ),
    decreases a.len(),
{
    if a.len() > 0 {
        lemma_tracks_items_eq(a.skip(1), b.skip(1), t);
    }
}

/// Prove that borrowing an [`OwnedHints`] via `track_slices` + `as_hints` yields
/// identical canonical wire bytes and capacity to the owned representation.
pub proof fn lemma_borrowed_hints_bytes_eq(v: OwnedHints, h: Hints)
    requires
        h.contract@ == v.contract@,
        h.program@ == v.program@,
        h.launch@ == v.launch@,
        h.observations@ == v.observations@,
        h.scoped@ == v.scoped@,
        h.reads_from@ == v.reads_from@,
        h.tracks@.len() == v.tracks@.len(),
        forall|i: int|
            0 <= i < h.tracks@.len() ==> {
                let x = #[trigger] h.tracks@[i];
                let y = v.tracks@[i];
                x.loop_statement == y.loop_statement && x.bindings@ == y.bindings@ && x.nodes@
                    == y.nodes@ && x.root == y.root
            },
    ensures
        hints_bytes(h) == owned_hints_bytes(v),
        hints_capacity(h) == owned_hints_capacity(v),
{
    reveal(hint_table);
    lemma_tracks_items_eq(h.tracks@, v.tracks@, seq![]);
    if valid_tracks(h.tracks@) {
        assert forall|i: int| 0 <= i < v.tracks@.len() implies valid_owned_track(
            #[trigger] v.tracks@[i],
        ) by {
            assert(valid_track(h.tracks@[i]));
        }
    }
    if valid_owned_tracks(v.tracks@) {
        assert forall|i: int| 0 <= i < h.tracks@.len() implies valid_track(
            #[trigger] h.tracks@[i],
        ) by {
            assert(valid_owned_track(v.tracks@[i]));
        }
    }
    assert(valid_tracks(h.tracks@) == valid_owned_tracks(v.tracks@));
}

/// Freeze a complete 3-primitive [`Hints`] envelope into canonical `'H'` v1 wire bytes.
pub fn freeze_hints(h: &Hints<'_>) -> (r: Result<Vec<u8>, WireError>)
    ensures
        r.is_ok() == hints_capacity(*h),
        r is Ok ==> r->Ok_0@ == hints_bytes(*h),
{
    let mut out = Vec::new();
    let ghost t = Seq::<u8>::empty();
    let ghost tr = tracks_bytes(h.tracks@, t);
    let ghost rf = reads_froms_bytes(h.reads_from@, tr);
    let ghost sc = scoped_bytes(h.scoped@, rf);
    let ghost obs = observations_bytes(h.observations@, sc);
    let ghost l_part = blob(h.launch@, obs);
    let ghost p_part = blob(h.program@, l_part);
    let ghost body = blob(h.contract@, p_part);
    put_tag(&mut out, b'H', Ghost(tag(1, body)))?;
    put_tag(&mut out, 1, Ghost(body))?;
    put_blob(&mut out, h.contract, Ghost(p_part))?;
    put_blob(&mut out, h.program, Ghost(l_part))?;
    put_blob(&mut out, h.launch, Ghost(obs))?;
    put_observations(&mut out, h.observations, Ghost(sc))?;
    put_scoped_table(&mut out, h.scoped, Ghost(rf))?;
    put_reads_froms(&mut out, h.reads_from, Ghost(tr))?;
    put_tracks(&mut out, h.tracks, Ghost(t))?;
    assert(hints_bytes(*h) =~= out@);
    Ok(out)
}

/// Decode one canonical `'H'` v1 hints frame, rejecting malformed, truncated, or trailing input.
pub fn read_hints(bytes: &[u8]) -> (r: Result<OwnedHints, WireError>)
    ensures
        r is Ok ==> canonical_hints(r->Ok_0, bytes@),
        forall|v: OwnedHints| #[trigger]
            canonical_hints(v, bytes@) ==> r is Ok && same_hints(v, r->Ok_0),
        forall|a: OwnedHints, b: OwnedHints|
            #![trigger canonical_hints(a, bytes@), canonical_hints(b, bytes@)]
            canonical_hints(a, bytes@) && canonical_hints(b, bytes@) ==> same_hints(a, b),
{
    if bytes.len() > MAX_BYTES {
        return Err(WireError::Capacity);
    }
    let (object, s) = get_tag(bytes)?;
    let (version, s) = get_tag(s)?;
    if object != b'H' || version != 1 {
        return Err(WireError::InvalidTag);
    }
    let (contract, s) = get_blob(s)?;
    let (program, s) = get_blob(s)?;
    let (launch, s) = get_blob(s)?;
    let (observations, s) = get_observations(s)?;
    let (scoped, s) = get_scoped_table(s)?;
    let (reads_from, s) = get_reads_froms(s)?;
    let (tracks, s) = get_owned_tracks(s)?;
    if !s.is_empty() {
        return Err(WireError::TrailingBytes);
    }
    assert(s@ =~= seq![]);
    let value = OwnedHints { contract, program, launch, observations, scoped, reads_from, tracks };
    assert(owned_hints_bytes(value) =~= bytes@);
    Ok(value)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn sample_owned() -> OwnedHints {
        let vid = |node: u32| ValueId { node, output: 0 };
        OwnedHints {
            contract: b"S-frame".to_vec(),
            program: b"P-frame".to_vec(),
            launch: b"L-frame".to_vec(),
            observations: vec![Represents {
                statement: 3,
                result: RegF32 { id: 2 },
                value: vid(7),
                index: 11,
            }],
            scoped: vec![
                ScopedRepresents {
                    statement: 0,
                    scope: HintScope::TopLevel,
                    result: RegF32 { id: 0 },
                    value: vid(1),
                    slice: TargetSlice::Point { index: 5 },
                },
                ScopedRepresents {
                    statement: 4,
                    scope: HintScope::LoopHeader { loop_statement: 4 },
                    result: RegF32 { id: 1 },
                    value: vid(2),
                    slice: TargetSlice::RecurrencePrefix {
                        iv: Reg32 { id: 3 },
                    },
                },
                ScopedRepresents {
                    statement: 2,
                    scope: HintScope::LoopBody {
                        loop_statement: 4,
                        body_statement: 2,
                    },
                    result: RegF32 { id: 2 },
                    value: vid(3),
                    slice: TargetSlice::SymbolicCoord,
                },
            ],
            reads_from: vec![ReadsFrom {
                consumer_statement: 5,
                consumer_scope: HintScope::LoopBody {
                    loop_statement: 4,
                    body_statement: 5,
                },
                producer_statement: 1,
                producer_scope: HintScope::TopLevel,
                generation_stride: 2,
                generation_offset: -3,
            }],
            tracks: vec![OwnedTrack {
                loop_statement: 4,
                bindings: vec![
                    TrackBinding::Register {
                        reg: RegF32 { id: 0 },
                        projection: Projection::Ideal,
                    },
                    TrackBinding::Register {
                        reg: RegF32 { id: 1 },
                        projection: Projection::Decoded,
                    },
                    TrackBinding::Register {
                        reg: RegF32 { id: 2 },
                        projection: Projection::Bits,
                    },
                    TrackBinding::SpecValue { value: vid(9) },
                ],
                nodes: vec![
                    Expr::BoolLit { bool_val: true },
                    Expr::IntLit { int_val: -42 },
                    Expr::RealLit {
                        real_val: CoreDy { m: -17, e: -12 },
                    },
                    Expr::Dim { id: 0 },
                    Expr::Scalar { id: 1 },
                    Expr::Coord { axis: 2 },
                    Expr::Local { depth: 1 },
                    Expr::Read {
                        buf: 0,
                        index: vid(5),
                    },
                    Expr::Length { buf: 0, axis: 1 },
                    Expr::If {
                        cond: vid(0),
                        then_expr: vid(2),
                        else_expr: vid(4),
                    },
                    Expr::Unary {
                        unary_op: UnaryOp::Rsqrt,
                        arg: vid(2),
                    },
                    Expr::Binary {
                        binary_op: BinaryOp::Sub,
                        lhs: vid(4),
                        rhs: vid(2),
                    },
                    Expr::Cast {
                        to: Storage::Bf16,
                        arg: vid(2),
                    },
                    Expr::Quantize {
                        to: Storage::F32,
                        arg: vid(2),
                    },
                    Expr::Decode {
                        from: Storage::E4m3,
                        bits: vid(4),
                    },
                    Expr::Reduce {
                        kind: ReduceKind::Max,
                        lo: vid(1),
                        hi: vid(3),
                        body: vid(11),
                    },
                    Expr::Fold {
                        init: vid(2),
                        lo: vid(1),
                        hi: vid(3),
                        step: vid(11),
                    },
                    Expr::Let {
                        value: vid(1),
                        body: vid(6),
                    },
                    Expr::At {
                        value: vid(4),
                        extent: 128,
                        index: vid(5),
                    },
                ],
                root: vid(11),
            }],
        }
    }

    #[test]
    fn hints_round_trip_canonical_bytes() {
        let orig = sample_owned();
        let ts = orig.track_slices();
        let borrowed = orig.as_hints(&ts);
        let bytes = freeze_hints(&borrowed).unwrap();
        assert_eq!(&bytes[..2], b"H\x01");
        let decoded = read_hints(&bytes).unwrap();
        assert_eq!(decoded, orig);
        let ts2 = decoded.track_slices();
        let reencoded = freeze_hints(&decoded.as_hints(&ts2)).unwrap();
        assert_eq!(reencoded, bytes);

        // Empty hints frame round-trips cleanly.
        let empty = OwnedHints {
            contract: vec![],
            program: vec![],
            launch: vec![],
            observations: vec![],
            scoped: vec![],
            reads_from: vec![],
            tracks: vec![],
        };
        let empty_bytes = freeze_hints(&empty.as_hints(&[])).unwrap();
        assert_eq!(read_hints(&empty_bytes).unwrap(), empty);
    }

    #[test]
    fn malformed_hints_are_rejected() {
        let orig = sample_owned();
        let ts = orig.track_slices();
        let bytes = freeze_hints(&orig.as_hints(&ts)).unwrap();

        // Truncated at every prefix length.
        for len in 0..bytes.len() {
            let err = read_hints(&bytes[..len]).unwrap_err();
            assert_eq!(err, WireError::Truncated, "prefix len {len}");
        }

        // Trailing bytes rejected.
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert_eq!(read_hints(&trailing).unwrap_err(), WireError::TrailingBytes);

        // Wrong magic and version rejected.
        let mut wrong_magic = bytes.clone();
        wrong_magic[0] = b'S';
        assert_eq!(read_hints(&wrong_magic).unwrap_err(), WireError::InvalidTag);

        let mut wrong_ver = bytes.clone();
        wrong_ver[1] = 2;
        assert_eq!(read_hints(&wrong_ver).unwrap_err(), WireError::InvalidTag);
    }
}
