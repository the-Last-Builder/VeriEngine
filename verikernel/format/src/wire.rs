//! Little-endian fields. A specification takes the remaining bytes as its last
//! argument. A reader must leave exactly that suffix; an appender reasons about
//! the same suffix in ghost code and never builds intermediate buffers.
use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum WireError {
    Capacity,
    Truncated,
    InvalidTag,
    TrailingBytes,
}

/// Bound both the complete object and individual byte/count claims. Readers
/// allocate only after consuming the corresponding bytes or complete elements.
pub const MAX_BYTES: usize = 128 * 1024 * 1024;

pub open spec fn written(
    before: Seq<u8>,
    after: Seq<u8>,
    body: Seq<u8>,
    tail: Seq<u8>,
    valid: bool,
    ok: bool,
) -> bool {
    if ok {
        valid && after.len() <= MAX_BYTES && before + body == after + tail
    } else {
        !valid || (before + body).len() > MAX_BYTES
    }
}

pub open spec fn decoded<T>(r: Result<(T, &[u8]), WireError>, v: T, tail: Seq<u8>) -> bool {
    r is Ok && r->Ok_0.0 == v && r->Ok_0.1@ == tail
}

pub open spec fn tag(b: u8, t: Seq<u8>) -> Seq<u8> {
    seq![b] + t
}

pub open spec fn word(v: u32, t: Seq<u8>) -> Seq<u8> {
    seq![(v & 255) as u8, ((v >> 8) & 255) as u8, ((v >> 16) & 255) as u8, (v >> 24) as u8] + t
}

pub open spec fn wide(v: u64, t: Seq<u8>) -> Seq<u8> {
    word((v & 0xffff_ffff) as u32, word((v >> 32) as u32, t))
}

pub open spec fn blob(v: Seq<u8>, t: Seq<u8>) -> Seq<u8> {
    word(v.len() as u32, v + t)
}

fn append(out: &mut Vec<u8>, bytes: &[u8], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, bytes@ + t, t, true, r.is_ok()),
{
    if bytes.len() > MAX_BYTES || out.len() > MAX_BYTES - bytes.len() {
        return Err(WireError::Capacity);
    }
    out.extend_from_slice(bytes);
    assert(out@ =~= old(out)@ + bytes@);
    proof {
        vstd::seq_lib::lemma_concat_associative(old(out)@, bytes@, t);
    }
    Ok(())
}

pub(crate) fn put_tag(out: &mut Vec<u8>, b: u8, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, tag(b, t), t, true, r.is_ok()),
{
    if out.len() >= MAX_BYTES {
        return Err(WireError::Capacity);
    }
    out.push(b);
    assert(old(out)@ + tag(b, t) =~= out@ + t);
    Ok(())
}

pub(crate) fn put_word(out: &mut Vec<u8>, v: u32, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, word(v, t), t, true, r.is_ok()),
{
    assert((v & 255) <= 255 && ((v >> 8) & 255) <= 255 && ((v >> 16) & 255) <= 255 && (v >> 24)
        <= 255) by (bit_vector);
    let bytes = [(v & 255) as u8, ((v >> 8) & 255) as u8, ((v >> 16) & 255) as u8, (v >> 24) as u8];
    assert(bytes@ + t =~= word(v, t));
    append(out, &bytes, Ghost(t))
}

pub(crate) fn put_wide(out: &mut Vec<u8>, v: u64, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, wide(v, t), t, true, r.is_ok()),
{
    assert((v >> 32) <= u32::MAX && (v & 0xffff_ffff) <= u32::MAX) by (bit_vector);
    let hi = (v >> 32) as u32;
    put_word(out, (v & 0xffff_ffff) as u32, Ghost(word(hi, t)))?;
    put_word(out, hi, Ghost(t))
}

pub(crate) fn put_count(out: &mut Vec<u8>, n: usize, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, word(n as u32, t), t, n <= MAX_BYTES, r.is_ok()),
{
    if n > MAX_BYTES {
        return Err(WireError::Capacity);
    }
    put_word(out, n as u32, Ghost(t))
}

pub(crate) fn put_blob(out: &mut Vec<u8>, v: &[u8], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, blob(v@, t), t, v.len() <= MAX_BYTES, r.is_ok()),
{
    put_count(out, v.len(), Ghost(v@ + t))?;
    append(out, v, Ghost(t))
}

pub(crate) fn get_tag(s: &[u8]) -> (r: Result<(u8, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == tag(r->Ok_0.0, r->Ok_0.1@),
        forall|v: u8, t: Seq<u8>| s@ == #[trigger] tag(v, t) ==> decoded(r, v, t),
{
    if s.is_empty() {
        return Err(WireError::Truncated);
    }
    let (_, rest) = s.split_at(1);
    assert(s@ =~= tag(s@[0], rest@));
    assert forall|v: u8, t: Seq<u8>| s@ == #[trigger] tag(v, t) implies s@[0] == v && rest@
        == t by {
        assert(rest@ =~= t);
    }
    Ok((s[0], rest))
}

pub(crate) fn get_word(s: &[u8]) -> (r: Result<(u32, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == word(r->Ok_0.0, r->Ok_0.1@),
        forall|v: u32, t: Seq<u8>| s@ == #[trigger] word(v, t) ==> decoded(r, v, t),
{
    if s.len() < 4 {
        return Err(WireError::Truncated);
    }
    let (_, rest) = s.split_at(4);
    let a = s[0];
    let b = s[1];
    let c = s[2];
    let d = s[3];
    let v = (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24);
    assert(v == (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24) <==> (v
        & 255) as u8 == a && ((v >> 8) & 255) as u8 == b && ((v >> 16) & 255) as u8 == c && (v
        >> 24) as u8 == d) by (bit_vector);
    assert(s@ =~= word(v, rest@));
    assert forall|x: u32, t: Seq<u8>| s@ == #[trigger] word(x, t) implies v == x && rest@ == t by {
        assert(rest@ =~= t);
        assert((x & 255) as u8 == a && ((x >> 8) & 255) as u8 == b && ((x >> 16) & 255) as u8 == c
            && (x >> 24) as u8 == d);
        assert((x & 255) as u8 == a && ((x >> 8) & 255) as u8 == b && ((x >> 16) & 255) as u8 == c
            && (x >> 24) as u8 == d ==> x == (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | (
        (d as u32) << 24)) by (bit_vector);
    }
    Ok((v, rest))
}

pub(crate) fn get_wide(s: &[u8]) -> (r: Result<(u64, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == wide(r->Ok_0.0, r->Ok_0.1@),
        forall|v: u64, t: Seq<u8>| s@ == #[trigger] wide(v, t) ==> decoded(r, v, t),
{
    let (lo, s) = get_word(s)?;
    let (hi, rest) = get_word(s)?;
    let v = (lo as u64) | ((hi as u64) << 32);
    assert forall|x: u64|
        x == (lo as u64) | ((hi as u64) << 32) <==> (x & 0xffff_ffff) as u32 == lo && (x
            >> 32) as u32 == hi by {
        assert(x == (lo as u64) | ((hi as u64) << 32) <==> (x & 0xffff_ffff) as u32 == lo && (x
            >> 32) as u32 == hi) by (bit_vector);
    }
    Ok((v, rest))
}

pub(crate) fn get_count(s: &[u8]) -> (r: Result<(usize, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0 <= MAX_BYTES && s@ == word(r->Ok_0.0 as u32, r->Ok_0.1@),
        forall|v: u32, t: Seq<u8>|
            v <= MAX_BYTES && s@ == #[trigger] word(v, t) ==> decoded(r, v as usize, t),
{
    let (n, rest) = get_word(s)?;
    if n as usize > MAX_BYTES {
        // Every counted element occupies at least one byte. A count larger
        // than the entire frame cannot describe complete input.
        return Err(WireError::Truncated);
    }
    Ok((n as usize, rest))
}

pub(crate) fn get_blob(s: &[u8]) -> (r: Result<(Vec<u8>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == blob(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<u8>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] blob(v, t) ==> r is Ok && r->Ok_0.0@ == v
                && r->Ok_0.1@ == t,
{
    let (n, data) = get_count(s)?;
    if n > data.len() {
        return Err(WireError::Truncated);
    }
    let (head, rest) = data.split_at(n);
    assert(data@ =~= head@ + rest@);
    assert forall|v: Seq<u8>, t: Seq<u8>|
        v.len() <= MAX_BYTES && s@ == #[trigger] blob(v, t) implies head@ == v && rest@ == t by {
        assert(head@ =~= v);
        assert(rest@ =~= t);
    }
    Ok((vstd::slice::slice_to_vec(head), rest))
}

pub open spec fn flag(v: bool, t: Seq<u8>) -> Seq<u8> {
    match v {
        false => tag(0, t),
        true => tag(1, t),
    }
}

pub(crate) fn put_flag(out: &mut Vec<u8>, v: bool, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, flag(v, t), t, true, r.is_ok()),
{
    match v {
        false => { put_tag(out, 0, Ghost(t)) },
        true => { put_tag(out, 1, Ghost(t)) },
    }
}

pub(crate) fn get_flag(s: &[u8]) -> (r: Result<(bool, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == flag(r->Ok_0.0, r->Ok_0.1@),
        forall|v: bool, t: Seq<u8>| s@ == #[trigger] flag(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => { Ok((false, s)) },
        1 => { Ok((true, s)) },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn optional_word(v: Option<u32>, t: Seq<u8>) -> Seq<u8> {
    match v {
        None => tag(0, t),
        Some(n) => tag(1, word(n, t)),
    }
}

pub(crate) fn put_optional_word(out: &mut Vec<u8>, v: Option<u32>, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, optional_word(v, t), t, true, r.is_ok()),
{
    match v {
        None => { put_tag(out, 0, Ghost(t)) },
        Some(n) => {
            put_tag(out, 1, Ghost(word(n, t)))?;
            put_word(out, n, Ghost(t))
        },
    }
}

pub(crate) fn get_optional_word(s: &[u8]) -> (r: Result<(Option<u32>, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == optional_word(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Option<u32>, t: Seq<u8>|
            s@ == #[trigger] optional_word(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => { Ok((None, s)) },
        1 => {
            let (n, s) = get_word(s)?;
            Ok((Some(n), s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

// Encode the first element, then continue with the remaining elements. This
// recursion exists only in the specification; both traversals are iterative.
pub open spec fn items<T>(xs: Seq<T>, encode: spec_fn(T, Seq<u8>) -> Seq<u8>, t: Seq<u8>) -> Seq<u8>
    decreases xs.len(),
{
    if xs.len() == 0 {
        t
    } else {
        encode(xs[0], items(xs.skip(1), encode, t))
    }
}

pub(crate) proof fn push_item<T>(
    xs: Seq<T>,
    x: T,
    encode: spec_fn(T, Seq<u8>) -> Seq<u8>,
    t: Seq<u8>,
)
    ensures
        items(xs.push(x), encode, t) == items(xs, encode, encode(x, t)),
    decreases xs.len(),
{
    reveal_with_fuel(items, 2);
    if xs.len() == 0 {
        assert(xs.push(x).skip(1).len() == 0);
    } else {
        assert(xs.push(x).skip(1) =~= xs.skip(1).push(x));
        push_item(xs.skip(1), x, encode, t);
    }
}

pub(crate) proof fn next_item<T>(
    xs: Seq<T>,
    i: int,
    encode: spec_fn(T, Seq<u8>) -> Seq<u8>,
    t: Seq<u8>,
)
    requires
        0 <= i < xs.len(),
    ensures
        items(xs.skip(i), encode, t) == encode(xs[i], items(xs.skip(i + 1), encode, t)),
{
    assert(xs.skip(i).skip(1) =~= xs.skip(i + 1));
}

} // verus!
