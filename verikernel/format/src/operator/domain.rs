use super::extent::*;
use super::numbers::*;
use super::tags::*;
use crate::wire::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn dimension(v: DimBound, t: Seq<u8>) -> Seq<u8> {
    wide(v.min, wide(v.max, wide(v.multiple_of, t)))
}

pub(super) fn put_dimension(out: &mut Vec<u8>, v: DimBound, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, dimension(v, t), t, true, r.is_ok()),
{
    put_wide(out, v.min, Ghost(wide(v.max, wide(v.multiple_of, t))))?;
    put_wide(out, v.max, Ghost(wide(v.multiple_of, t)))?;
    put_wide(out, v.multiple_of, Ghost(t))
}

pub(super) fn get_dimension(s: &[u8]) -> (r: Result<(DimBound, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == dimension(r->Ok_0.0, r->Ok_0.1@),
        forall|v: DimBound, t: Seq<u8>| s@ == #[trigger] dimension(v, t) ==> decoded(r, v, t),
{
    let (min, s) = get_wide(s)?;
    let (max, s) = get_wide(s)?;
    let (multiple_of, s) = get_wide(s)?;
    Ok((DimBound { min, max, multiple_of }, s))
}

#[verifier::opaque]
pub open spec fn scalar(v: ScalarDecl, t: Seq<u8>) -> Seq<u8> {
    storage(v.dtype, optional_word(v.binds_dim, flag(v.positive, value_range(v.value_range, t))))
}

pub(super) fn put_scalar(out: &mut Vec<u8>, v: &ScalarDecl, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, scalar(*v, t), t, true, r.is_ok()),
{
    proof {
        reveal(scalar);
    }
    let ghost range = value_range(v.value_range, t);
    put_storage(out, v.dtype, Ghost(optional_word(v.binds_dim, flag(v.positive, range))))?;
    put_optional_word(out, v.binds_dim, Ghost(flag(v.positive, range)))?;
    put_flag(out, v.positive, Ghost(range))?;
    put_value_range(out, v.value_range, Ghost(t))
}

pub(super) fn get_scalar(s: &[u8]) -> (r: Result<(ScalarDecl, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == scalar(r->Ok_0.0, r->Ok_0.1@),
        forall|v: ScalarDecl, t: Seq<u8>| s@ == #[trigger] scalar(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(scalar);
    }
    let (dtype, s) = get_storage(s)?;
    let (binds_dim, s) = get_optional_word(s)?;
    let (positive, s) = get_flag(s)?;
    let (value_range, s) = get_value_range(s)?;
    Ok((ScalarDecl { dtype, binds_dim, positive, value_range }, s))
}

pub open spec fn uniqueness(v: Option<Uniqueness>, t: Seq<u8>) -> Seq<u8> {
    match v {
        None => tag(0, t),
        Some(Uniqueness::Unique) => tag(1, tag(0, t)),
        Some(Uniqueness::UniqueExcept(x)) => tag(1, tag(1, signed(x, t))),
    }
}

fn put_uniqueness(out: &mut Vec<u8>, v: Option<Uniqueness>, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, uniqueness(v, t), t, true, r.is_ok()),
{
    match v {
        None => put_tag(out, 0, Ghost(t)),
        Some(Uniqueness::Unique) => {
            put_tag(out, 1, Ghost(tag(0, t)))?;
            put_tag(out, 0, Ghost(t))
        },
        Some(Uniqueness::UniqueExcept(x)) => {
            put_tag(out, 1, Ghost(tag(1, signed(x, t))))?;
            put_tag(out, 1, Ghost(signed(x, t)))?;
            put_signed(out, x, Ghost(t))
        },
    }
}

fn get_uniqueness(s: &[u8]) -> (r: Result<(Option<Uniqueness>, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == uniqueness(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Option<Uniqueness>, t: Seq<u8>|
            s@ == #[trigger] uniqueness(v, t) ==> decoded(r, v, t),
{
    let (present, s) = get_tag(s)?;
    match present {
        0 => Ok((None, s)),
        1 => {
            let (kind, s) = get_tag(s)?;
            match kind {
                0 => Ok((Some(Uniqueness::Unique), s)),
                1 => {
                    let (x, s) = get_signed(s)?;
                    Ok((Some(Uniqueness::UniqueExcept(x)), s))
                },
                _ => Err(WireError::InvalidTag),
            }
        },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn same_buffer(v: BufferDecl, w: BufferDecl) -> bool {
    &&& v.dtype == w.dtype
    &&& v.shape@ == w.shape@
    &&& v.value_range == w.value_range
    &&& v.elem_invariant == w.elem_invariant
}

#[verifier::opaque]
pub open spec fn buffer(v: BufferDecl, t: Seq<u8>) -> Seq<u8> {
    storage(v.dtype, shape(v.shape@, value_range(v.value_range, uniqueness(v.elem_invariant, t))))
}

fn put_buffer(out: &mut Vec<u8>, v: &BufferDecl, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, buffer(*v, t), t, valid_shape(v.shape@), r.is_ok()),
{
    proof {
        reveal(buffer);
    }
    let ghost unique = uniqueness(v.elem_invariant, t);
    let ghost range = value_range(v.value_range, unique);
    put_storage(out, v.dtype, Ghost(shape(v.shape@, range)))?;
    put_shape(out, &v.shape, Ghost(range))?;
    put_value_range(out, v.value_range, Ghost(unique))?;
    put_uniqueness(out, v.elem_invariant, Ghost(t))
}

fn get_buffer(s: &[u8]) -> (r: Result<(BufferDecl, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_shape(r->Ok_0.0.shape@) && s@ == buffer(r->Ok_0.0, r->Ok_0.1@),
        forall|v: BufferDecl, t: Seq<u8>|
            valid_shape(v.shape@) && s@ == #[trigger] buffer(v, t) ==> r is Ok && same_buffer(
                v,
                r->Ok_0.0,
            ) && r->Ok_0.1@ == t,
{
    proof {
        reveal(buffer);
    }
    let (dtype, s) = get_storage(s)?;
    let (shape, s) = get_shape(s)?;
    let (value_range, s) = get_value_range(s)?;
    let (elem_invariant, s) = get_uniqueness(s)?;
    Ok((BufferDecl { dtype, shape, value_range, elem_invariant }, s))
}

pub open spec fn valid_buffers(v: Seq<BufferDecl>) -> bool {
    &&& v.len() <= MAX_BYTES
    &&& forall|i: int| 0 <= i < v.len() ==> valid_shape(v[i].shape@)
}

pub open spec fn same_buffers(v: Seq<BufferDecl>, w: Seq<BufferDecl>) -> bool {
    &&& v.len() == w.len()
    &&& forall|i: int| 0 <= i < v.len() ==> same_buffer(v[i], w[i])
}

#[verifier::opaque]
pub open spec fn buffers(v: Seq<BufferDecl>, t: Seq<u8>) -> Seq<u8> {
    word(v.len() as u32, items(v, |x: BufferDecl, t: Seq<u8>| buffer(x, t), t))
}

pub(super) fn put_buffers(out: &mut Vec<u8>, v: &[BufferDecl], Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, buffers(v@, t), t, valid_buffers(v@), r.is_ok()),
{
    proof {
        reveal(buffers);
    }
    let ghost f = |x: BufferDecl, t: Seq<u8>| buffer(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: BufferDecl, t: Seq<u8>| buffer(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + buffers(v@, t) == out@ + items(v@.skip(i as int), f, t),
            forall|j: int| 0 <= j < i ==> valid_shape(v@[j].shape@),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_buffer(out, &v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_buffers(s: &[u8]) -> (r: Result<(Vec<BufferDecl>, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_buffers(r->Ok_0.0@) && s@ == buffers(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<BufferDecl>, t: Seq<u8>|
            valid_buffers(v) && s@ == #[trigger] buffers(v, t) ==> r is Ok && same_buffers(
                v,
                r->Ok_0.0@,
            ) && r->Ok_0.1@ == t,
{
    proof {
        reveal(buffers);
    }
    let ghost f = |x: BufferDecl, t: Seq<u8>| buffer(x, t);
    let (n, body) = get_count(s)?;
    let mut rest = body;
    let mut out = Vec::<BufferDecl>::new();
    assert forall|v: Seq<BufferDecl>| #[trigger] v.skip(0) == v by {
        assert(v.skip(0) =~= v);
    }
    while out.len() < n
        invariant
            f == (|x: BufferDecl, t: Seq<u8>| buffer(x, t)),
            out@.len() <= n <= MAX_BYTES,
            s@ == word(n as u32, body@),
            body@ == items(out@, f, rest@),
            forall|j: int| 0 <= j < out@.len() ==> valid_shape(out@[j].shape@),
            forall|v: Seq<BufferDecl>, t: Seq<u8>|
                valid_buffers(v) && s@ == #[trigger] buffers(v, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> same_buffer(v[j], out@[j])
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<BufferDecl>, t: Seq<u8>|
            valid_buffers(v) && s@ == #[trigger] buffers(v, t) implies rest@ == buffer(
            v[prev.len() as int],
            items(v.skip(prev.len() as int + 1), f, t),
        ) by {
            next_item(v, prev.len() as int, f, t);
        }
        let (x, tail) = get_buffer(rest)?;
        proof {
            push_item(prev, x, f, tail@);
        }
        out.push(x);
        rest = tail;
    }
    Ok((out, rest))
}

pub(super) proof fn buffers_encoding(v: Seq<BufferDecl>, w: Seq<BufferDecl>, t: Seq<u8>)
    requires
        same_buffers(v, w),
    ensures
        buffers(v, t) == buffers(w, t),
        valid_buffers(v) == valid_buffers(w),
        items(v, |x: BufferDecl, s: Seq<u8>| buffer(x, s), t) == items(
            w,
            |x: BufferDecl, s: Seq<u8>| buffer(x, s),
            t,
        ),
    decreases v.len(),
{
    reveal(buffers);
    reveal(buffer);
    if v.len() > 0 {
        assert(same_buffer(v[0], w[0]));
        assert forall|i: int| 0 <= i < v.skip(1).len() implies same_buffer(
            v.skip(1)[i],
            w.skip(1)[i],
        ) by {
            assert(same_buffer(v[i + 1], w[i + 1]));
        }
        buffers_encoding(v.skip(1), w.skip(1), t);
    }
    assert forall|i: int| 0 <= i < v.len() implies valid_shape(v[i].shape@) == valid_shape(
        w[i].shape@,
    ) by {
        assert(same_buffer(v[i], w[i]));
    }
}

} // verus!
