//! Raw two's-complement little-endian fields. A dyadic is a pair, not its
//! normalized value; even zero retains its original exponent.
use crate::wire::*;
use verimath_model::{CoreDy, CoreValueRange};
use vstd::prelude::*;

verus! {

pub open spec fn signed(v: i64, t: Seq<u8>) -> Seq<u8> {
    wide(
        if v < 0 {
            (v + 0x1_0000_0000_0000_0000int) as u64
        } else {
            v as u64
        },
        t,
    )
}

pub(super) fn put_signed(out: &mut Vec<u8>, v: i64, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, signed(v, t), t, true, r.is_ok()),
{
    let bits = if v < 0 {
        (v as i128 + 0x1_0000_0000_0000_0000i128) as u64
    } else {
        v as u64
    };
    put_wide(out, bits, Ghost(t))
}

pub(super) fn get_signed(s: &[u8]) -> (r: Result<(i64, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == signed(r->Ok_0.0, r->Ok_0.1@),
        forall|v: i64, t: Seq<u8>| s@ == #[trigger] signed(v, t) ==> decoded(r, v, t),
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
pub open spec fn mantissa(v: i128, t: Seq<u8>) -> Seq<u8> {
    let bits = bits128(v);
    wide((bits & 0xffff_ffff_ffff_ffff) as u64, wide((bits >> 64) as u64, t))
}

fn put_mantissa(out: &mut Vec<u8>, v: i128, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, mantissa(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(mantissa);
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

fn get_mantissa(s: &[u8]) -> (r: Result<(i128, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == mantissa(r->Ok_0.0, r->Ok_0.1@),
        forall|v: i128, t: Seq<u8>| s@ == #[trigger] mantissa(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(mantissa);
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

pub open spec fn dyadic(v: CoreDy, t: Seq<u8>) -> Seq<u8> {
    mantissa(v.m, signed(v.e, t))
}

pub(super) fn put_dyadic(out: &mut Vec<u8>, v: CoreDy, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, dyadic(v, t), t, true, r.is_ok()),
{
    put_mantissa(out, v.m, Ghost(signed(v.e, t)))?;
    put_signed(out, v.e, Ghost(t))
}

pub(super) fn get_dyadic(s: &[u8]) -> (r: Result<(CoreDy, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == dyadic(r->Ok_0.0, r->Ok_0.1@),
        forall|v: CoreDy, t: Seq<u8>| s@ == #[trigger] dyadic(v, t) ==> decoded(r, v, t),
{
    let (m, s) = get_mantissa(s)?;
    let (e, s) = get_signed(s)?;
    Ok((CoreDy { m, e }, s))
}

#[verifier::opaque]
pub open spec fn value_range(v: Option<CoreValueRange>, t: Seq<u8>) -> Seq<u8> {
    match v {
        None => tag(0, t),
        Some(range) => tag(1, dyadic(range.lo, dyadic(range.hi, t))),
    }
}

pub(super) fn put_value_range(
    out: &mut Vec<u8>,
    v: Option<CoreValueRange>,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, value_range(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(value_range);
    }
    match v {
        None => put_tag(out, 0, Ghost(t)),
        Some(range) => {
            put_tag(out, 1, Ghost(dyadic(range.lo, dyadic(range.hi, t))))?;
            put_dyadic(out, range.lo, Ghost(dyadic(range.hi, t)))?;
            put_dyadic(out, range.hi, Ghost(t))
        },
    }
}

pub(super) fn get_value_range(s: &[u8]) -> (r: Result<(Option<CoreValueRange>, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == value_range(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Option<CoreValueRange>, t: Seq<u8>|
            s@ == #[trigger] value_range(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(value_range);
    }
    let (present, s) = get_tag(s)?;
    match present {
        0 => Ok((None, s)),
        1 => {
            let (lo, s) = get_dyadic(s)?;
            let (hi, s) = get_dyadic(s)?;
            Ok((Some(CoreValueRange { lo, hi }), s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

} // verus!
