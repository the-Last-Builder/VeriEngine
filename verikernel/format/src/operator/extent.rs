//! Each Add, Mul or CeilDiv consumes one unit on its path. Leaves at
//! remaining depth zero are valid. The shape table is traversed separately.
use super::MAX_EXTENT_DEPTH;
use crate::wire::*;
use verimath_model::opspec::Extent;
use vstd::prelude::*;

verus! {

pub open spec fn extent_fits(v: Extent, depth: u32) -> bool
    decreases v,
{
    match v {
        Extent::Const { .. }
        | Extent::Dim { .. }
        | Extent::Div { .. }
        | Extent::Cdiv { .. } => true,
        Extent::Add(a, b) | Extent::Mul(a, b) => depth > 0 && extent_fits(*a, (depth - 1) as u32)
            && extent_fits(*b, (depth - 1) as u32),
        Extent::CeilDiv(a, _) => depth > 0 && extent_fits(*a, (depth - 1) as u32),
    }
}

pub open spec fn extent(v: Extent, t: Seq<u8>) -> Seq<u8>
    decreases v,
{
    match v {
        Extent::Const { val } => tag(0, wide(val, t)),
        Extent::Dim { dim_id } => tag(1, word(dim_id, t)),
        Extent::Div { dim_id, divisor } => tag(2, word(dim_id, wide(divisor, t))),
        Extent::Cdiv { dim_id, divisor } => tag(3, word(dim_id, wide(divisor, t))),
        Extent::Add(a, b) => tag(4, extent(*a, extent(*b, t))),
        Extent::Mul(a, b) => tag(5, extent(*a, extent(*b, t))),
        Extent::CeilDiv(a, divisor) => tag(6, extent(*a, wide(divisor, t))),
    }
}

fn put_extent(out: &mut Vec<u8>, v: &Extent, depth: u32, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, extent(*v, t), t, extent_fits(*v, depth), r.is_ok()),
    decreases depth,
{
    match v {
        Extent::Const { val } => {
            put_tag(out, 0, Ghost(wide(*val, t)))?;
            put_wide(out, *val, Ghost(t))
        },
        Extent::Dim { dim_id } => {
            put_tag(out, 1, Ghost(word(*dim_id, t)))?;
            put_word(out, *dim_id, Ghost(t))
        },
        Extent::Div { dim_id, divisor } => {
            put_tag(out, 2, Ghost(word(*dim_id, wide(*divisor, t))))?;
            put_word(out, *dim_id, Ghost(wide(*divisor, t)))?;
            put_wide(out, *divisor, Ghost(t))
        },
        Extent::Cdiv { dim_id, divisor } => {
            put_tag(out, 3, Ghost(word(*dim_id, wide(*divisor, t))))?;
            put_word(out, *dim_id, Ghost(wide(*divisor, t)))?;
            put_wide(out, *divisor, Ghost(t))
        },
        Extent::Add(a, b) => {
            if depth == 0 {
                return Err(WireError::Capacity);
            }
            put_tag(out, 4, Ghost(extent(**a, extent(**b, t))))?;
            put_extent(out, a, depth - 1, Ghost(extent(**b, t)))?;
            put_extent(out, b, depth - 1, Ghost(t))
        },
        Extent::Mul(a, b) => {
            if depth == 0 {
                return Err(WireError::Capacity);
            }
            put_tag(out, 5, Ghost(extent(**a, extent(**b, t))))?;
            put_extent(out, a, depth - 1, Ghost(extent(**b, t)))?;
            put_extent(out, b, depth - 1, Ghost(t))
        },
        Extent::CeilDiv(a, divisor) => {
            if depth == 0 {
                return Err(WireError::Capacity);
            }
            put_tag(out, 6, Ghost(extent(**a, wide(*divisor, t))))?;
            put_extent(out, a, depth - 1, Ghost(wide(*divisor, t)))?;
            put_wide(out, *divisor, Ghost(t))
        },
    }
}

fn get_extent(s: &[u8], depth: u32) -> (r: Result<(Extent, &[u8]), WireError>)
    ensures
        r is Ok ==> extent_fits(r->Ok_0.0, depth) && s@ == extent(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Extent, t: Seq<u8>|
            extent_fits(v, depth) && s@ == #[trigger] extent(v, t) ==> decoded(r, v, t),
    decreases depth,
{
    let ghost input = s@;
    let (b, s) = get_tag(s)?;
    // Expose the child encodings and their exact suffixes for the induction
    // hypotheses, without unfolding the rest of the tree.
    assert forall|v: Extent, t: Seq<u8>|
        extent_fits(v, depth) && input == #[trigger] extent(v, t) implies match v {
        Extent::Add(x, y) | Extent::Mul(x, y) => {
            &&& depth > 0
            &&& extent_fits(*x, (depth - 1) as u32)
            &&& extent_fits(*y, (depth - 1) as u32)
            &&& s@ == extent(*x, extent(*y, t))
        },
        Extent::CeilDiv(x, divisor) => {
            &&& depth > 0
            &&& extent_fits(*x, (depth - 1) as u32)
            &&& s@ == extent(*x, wide(divisor, t))
        },
        _ => true,
    } by {}
    match b {
        0 => {
            let (val, s) = get_wide(s)?;
            Ok((Extent::Const { val }, s))
        },
        1 => {
            let (dim_id, s) = get_word(s)?;
            Ok((Extent::Dim { dim_id }, s))
        },
        2 => {
            let (dim_id, s) = get_word(s)?;
            let (divisor, s) = get_wide(s)?;
            Ok((Extent::Div { dim_id, divisor }, s))
        },
        3 => {
            let (dim_id, s) = get_word(s)?;
            let (divisor, s) = get_wide(s)?;
            Ok((Extent::Cdiv { dim_id, divisor }, s))
        },
        4 => {
            if depth == 0 {
                return Err(WireError::Capacity);
            }
            let (lhs, s) = get_extent(s, depth - 1)?;
            let (rhs, s) = get_extent(s, depth - 1)?;
            Ok((Extent::Add(Box::new(lhs), Box::new(rhs)), s))
        },
        5 => {
            if depth == 0 {
                return Err(WireError::Capacity);
            }
            let (lhs, s) = get_extent(s, depth - 1)?;
            let (rhs, s) = get_extent(s, depth - 1)?;
            Ok((Extent::Mul(Box::new(lhs), Box::new(rhs)), s))
        },
        6 => {
            if depth == 0 {
                return Err(WireError::Capacity);
            }
            let (a, s) = get_extent(s, depth - 1)?;
            let (divisor, s) = get_wide(s)?;
            Ok((Extent::CeilDiv(Box::new(a), divisor), s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn valid_shape(v: Seq<Extent>) -> bool {
    &&& v.len() <= MAX_BYTES
    &&& forall|i: int| 0 <= i < v.len() ==> extent_fits(v[i], MAX_EXTENT_DEPTH)
}

#[verifier::opaque]
pub open spec fn shape(v: Seq<Extent>, t: Seq<u8>) -> Seq<u8> {
    word(v.len() as u32, items(v, |x: Extent, t: Seq<u8>| extent(x, t), t))
}

pub(super) fn put_shape(out: &mut Vec<u8>, v: &[Extent], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, shape(v@, t), t, valid_shape(v@), r.is_ok()),
{
    proof {
        reveal(shape);
    }
    let ghost f = |x: Extent, t: Seq<u8>| extent(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: Extent, t: Seq<u8>| extent(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + shape(v@, t) == out@ + items(v@.skip(i as int), f, t),
            forall|j: int| 0 <= j < i ==> extent_fits(v@[j], MAX_EXTENT_DEPTH),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_extent(out, &v[i], MAX_EXTENT_DEPTH, Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_shape(s: &[u8]) -> (r: Result<(Vec<Extent>, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_shape(r->Ok_0.0@) && s@ == shape(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<Extent>, t: Seq<u8>|
            valid_shape(v) && s@ == #[trigger] shape(v, t) ==> r is Ok && v == r->Ok_0.0@
                && r->Ok_0.1@ == t,
{
    proof {
        reveal(shape);
    }
    let ghost f = |x: Extent, t: Seq<u8>| extent(x, t);
    let (n, body) = get_count(s)?;
    let mut rest = body;
    let mut out = Vec::<Extent>::new();
    assert forall|v: Seq<Extent>| #[trigger] v.skip(0) == v by {
        assert(v.skip(0) =~= v);
    }
    while out.len() < n
        invariant
            f == (|x: Extent, t: Seq<u8>| extent(x, t)),
            out@.len() <= n <= MAX_BYTES,
            s@ == word(n as u32, body@),
            body@ == items(out@, f, rest@),
            forall|j: int| 0 <= j < out@.len() ==> extent_fits(out@[j], MAX_EXTENT_DEPTH),
            forall|v: Seq<Extent>, t: Seq<u8>|
                valid_shape(v) && s@ == #[trigger] shape(v, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> v[j] == out@[j]
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<Extent>, t: Seq<u8>|
            valid_shape(v) && s@ == #[trigger] shape(v, t) implies rest@ == extent(
            v[prev.len() as int],
            items(v.skip(prev.len() as int + 1), f, t),
        ) by {
            next_item(v, prev.len() as int, f, t);
        }
        let (x, tail) = get_extent(rest, MAX_EXTENT_DEPTH)?;
        proof {
            push_item(prev, x, f, tail@);
        }
        out.push(x);
        rest = tail;
    }
    assert forall|v: Seq<Extent>, t: Seq<u8>|
        valid_shape(v) && s@ == #[trigger] shape(v, t) implies v == out@ && rest@ == t by {
        assert(v =~= out@);
    }
    Ok((out, rest))
}

} // verus!
