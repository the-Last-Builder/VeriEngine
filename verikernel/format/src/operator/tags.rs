//! Explicit v1 tags, independent of Rust layout and discriminants.
use crate::wire::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub open spec fn storage(v: Storage, t: Seq<u8>) -> Seq<u8> {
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

pub(super) fn put_storage(out: &mut Vec<u8>, v: Storage, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, storage(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(storage);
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

pub(super) fn get_storage(s: &[u8]) -> (r: Result<(Storage, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == storage(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Storage, t: Seq<u8>| s@ == #[trigger] storage(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(storage);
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
pub open spec fn access(v: Access, t: Seq<u8>) -> Seq<u8> {
    tag(
        match v {
            Access::In => 0,
            Access::Out => 1,
            Access::InOut => 2,
        },
        t,
    )
}

pub(super) fn put_access(out: &mut Vec<u8>, v: Access, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, access(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(access);
    }
    let b = match v {
        Access::In => 0,
        Access::Out => 1,
        Access::InOut => 2,
    };
    put_tag(out, b, Ghost(t))
}

pub(super) fn get_access(s: &[u8]) -> (r: Result<(Access, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == access(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Access, t: Seq<u8>| s@ == #[trigger] access(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(access);
    }
    let (b, rest) = get_tag(s)?;
    let v = match b {
        0 => Access::In,
        1 => Access::Out,
        2 => Access::InOut,
        _ => return Err(WireError::InvalidTag),
    };
    Ok((v, rest))
}

#[verifier::opaque]
pub open spec fn unary(v: UnaryOp, t: Seq<u8>) -> Seq<u8> {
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

pub(super) fn put_unary(out: &mut Vec<u8>, v: UnaryOp, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, unary(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(unary);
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

pub(super) fn get_unary(s: &[u8]) -> (r: Result<(UnaryOp, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == unary(r->Ok_0.0, r->Ok_0.1@),
        forall|v: UnaryOp, t: Seq<u8>| s@ == #[trigger] unary(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(unary);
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
pub open spec fn binary(v: BinaryOp, t: Seq<u8>) -> Seq<u8> {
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

pub(super) fn put_binary(out: &mut Vec<u8>, v: BinaryOp, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, binary(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(binary);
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

pub(super) fn get_binary(s: &[u8]) -> (r: Result<(BinaryOp, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == binary(r->Ok_0.0, r->Ok_0.1@),
        forall|v: BinaryOp, t: Seq<u8>| s@ == #[trigger] binary(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(binary);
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
pub open spec fn reduction(v: ReduceKind, t: Seq<u8>) -> Seq<u8> {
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

pub(super) fn put_reduction(out: &mut Vec<u8>, v: ReduceKind, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, reduction(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(reduction);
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

pub(super) fn get_reduction(s: &[u8]) -> (r: Result<(ReduceKind, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == reduction(r->Ok_0.0, r->Ok_0.1@),
        forall|v: ReduceKind, t: Seq<u8>| s@ == #[trigger] reduction(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(reduction);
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
pub open spec fn scale(v: ToleranceScale, t: Seq<u8>) -> Seq<u8> {
    tag(
        match v {
            ToleranceScale::Exact => 0,
            ToleranceScale::Magnitude => 1,
        },
        t,
    )
}

pub(super) fn put_scale(out: &mut Vec<u8>, v: ToleranceScale, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, scale(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(scale);
    }
    let b = match v {
        ToleranceScale::Exact => 0,
        ToleranceScale::Magnitude => 1,
    };
    put_tag(out, b, Ghost(t))
}

pub(super) fn get_scale(s: &[u8]) -> (r: Result<(ToleranceScale, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == scale(r->Ok_0.0, r->Ok_0.1@),
        forall|v: ToleranceScale, t: Seq<u8>| s@ == #[trigger] scale(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(scale);
    }
    let (b, rest) = get_tag(s)?;
    let v = match b {
        0 => ToleranceScale::Exact,
        1 => ToleranceScale::Magnitude,
        _ => return Err(WireError::InvalidTag),
    };
    Ok((v, rest))
}

#[verifier::opaque]
pub open spec fn mode(v: Mode, t: Seq<u8>) -> Seq<u8> {
    tag(
        match v {
            Mode::ExactAlgebraic => 0,
            Mode::ExactBitwise => 1,
        },
        t,
    )
}

pub(super) fn put_mode(out: &mut Vec<u8>, v: Mode, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, mode(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(mode);
    }
    let b = match v {
        Mode::ExactAlgebraic => 0,
        Mode::ExactBitwise => 1,
    };
    put_tag(out, b, Ghost(t))
}

pub(super) fn get_mode(s: &[u8]) -> (r: Result<(Mode, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == mode(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Mode, t: Seq<u8>| s@ == #[trigger] mode(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(mode);
    }
    let (b, rest) = get_tag(s)?;
    let v = match b {
        0 => Mode::ExactAlgebraic,
        1 => Mode::ExactBitwise,
        _ => return Err(WireError::InvalidTag),
    };
    Ok((v, rest))
}

} // verus!
