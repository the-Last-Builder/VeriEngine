//! Flat, count-prefixed tables. Only buffer declarations contain nested Vecs;
//! shapes and buffers carry their additional bounds in the corresponding modules.
use super::domain::*;
use super::graph::*;
use super::policy::*;
use super::tags::*;
use crate::wire::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub type ItemEncoding<T> = spec_fn(T, Seq<u8>) -> Seq<u8>;

#[verifier::opaque]
pub open spec fn table<T>(v: Seq<T>, f: ItemEncoding<T>, t: Seq<u8>) -> Seq<u8> {
    word(v.len() as u32, items(v, f, t))
}

// Share the exact prefix argument across all tables whose elements have
// structural equality. Never reserve space from an untrusted count.
fn get_table<'a, T, F: Fn(&'a [u8]) -> Result<(T, &'a [u8]), WireError>>(
    s: &'a [u8],
    get: F,
    Ghost(f): Ghost<ItemEncoding<T>>,
) -> (r: Result<(Vec<T>, &'a [u8]), WireError>)
    requires
        forall|b: &'a [u8]| get.requires((b,)),
        forall|b: &'a [u8], r: Result<(T, &'a [u8]), WireError>| #[trigger]
            get.ensures((b,), r) ==> {
                &&& r is Ok ==> b@ == f(r->Ok_0.0, r->Ok_0.1@)
                &&& forall|x: T, t: Seq<u8>| b@ == #[trigger] f(x, t) ==> decoded(r, x, t)
            },
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == table(r->Ok_0.0@, f, r->Ok_0.1@),
        forall|v: Seq<T>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] table(v, f, t) ==> r is Ok && v == r->Ok_0.0@
                && r->Ok_0.1@ == t,
{
    proof {
        reveal(table);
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
                v.len() <= MAX_BYTES && s@ == #[trigger] table(v, f, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> v[j] == out@[j]
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<T>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] table(v, f, t) implies rest@ == f(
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
        v.len() <= MAX_BYTES && s@ == #[trigger] table(v, f, t) implies v == out@ && rest@ == t by {
        assert(v =~= out@);
    }
    Ok((out, rest))
}

pub open spec fn dimensions(v: Seq<DimBound>, t: Seq<u8>) -> Seq<u8> {
    table(v, |x: DimBound, t: Seq<u8>| dimension(x, t), t)
}

pub(super) fn put_dimensions(out: &mut Vec<u8>, v: &[DimBound], Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, dimensions(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(table);
    }
    let ghost f = |x: DimBound, t: Seq<u8>| dimension(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: DimBound, t: Seq<u8>| dimension(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + dimensions(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_dimension(out, v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_dimensions(s: &[u8]) -> (r: Result<(Vec<DimBound>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == dimensions(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<DimBound>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] dimensions(v, t) ==> r is Ok && v == r->Ok_0.0@
                && r->Ok_0.1@ == t,
{
    get_table(s, get_dimension, Ghost(|x: DimBound, t: Seq<u8>| dimension(x, t)))
}

pub open spec fn scalars(v: Seq<ScalarDecl>, t: Seq<u8>) -> Seq<u8> {
    table(v, |x: ScalarDecl, t: Seq<u8>| scalar(x, t), t)
}

pub(super) fn put_scalars(out: &mut Vec<u8>, v: &[ScalarDecl], Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, scalars(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(table);
    }
    let ghost f = |x: ScalarDecl, t: Seq<u8>| scalar(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: ScalarDecl, t: Seq<u8>| scalar(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + scalars(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_scalar(out, &v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_scalars(s: &[u8]) -> (r: Result<(Vec<ScalarDecl>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == scalars(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<ScalarDecl>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] scalars(v, t) ==> r is Ok && v == r->Ok_0.0@
                && r->Ok_0.1@ == t,
{
    get_table(s, get_scalar, Ghost(|x: ScalarDecl, t: Seq<u8>| scalar(x, t)))
}

pub open spec fn constraints(v: Seq<ValueId>, t: Seq<u8>) -> Seq<u8> {
    table(v, |x: ValueId, t: Seq<u8>| value_id(x, t), t)
}

pub(super) fn put_constraints(out: &mut Vec<u8>, v: &[ValueId], Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, constraints(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(table);
    }
    let ghost f = |x: ValueId, t: Seq<u8>| value_id(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: ValueId, t: Seq<u8>| value_id(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + constraints(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_value_id(out, v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_constraints(s: &[u8]) -> (r: Result<(Vec<ValueId>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == constraints(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<ValueId>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] constraints(v, t) ==> r is Ok && v
                == r->Ok_0.0@ && r->Ok_0.1@ == t,
{
    get_table(s, get_value_id, Ghost(|x: ValueId, t: Seq<u8>| value_id(x, t)))
}

pub open spec fn nodes(v: Seq<Expr>, t: Seq<u8>) -> Seq<u8> {
    table(v, |x: Expr, t: Seq<u8>| node(x, t), t)
}

pub(super) fn put_nodes(out: &mut Vec<u8>, v: &[Expr], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, nodes(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(table);
    }
    let ghost f = |x: Expr, t: Seq<u8>| node(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: Expr, t: Seq<u8>| node(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + nodes(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_node(out, &v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_nodes(s: &[u8]) -> (r: Result<(Vec<Expr>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == nodes(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<Expr>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] nodes(v, t) ==> r is Ok && v == r->Ok_0.0@
                && r->Ok_0.1@ == t,
{
    get_table(s, get_node, Ghost(|x: Expr, t: Seq<u8>| node(x, t)))
}

pub open spec fn outputs(v: Seq<OutputDef>, t: Seq<u8>) -> Seq<u8> {
    table(v, |x: OutputDef, t: Seq<u8>| output_def(x, t), t)
}

pub(super) fn put_outputs(out: &mut Vec<u8>, v: &[OutputDef], Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, outputs(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(table);
    }
    let ghost f = |x: OutputDef, t: Seq<u8>| output_def(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: OutputDef, t: Seq<u8>| output_def(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + outputs(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_output_def(out, &v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_outputs(s: &[u8]) -> (r: Result<(Vec<OutputDef>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == outputs(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<OutputDef>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] outputs(v, t) ==> r is Ok && v == r->Ok_0.0@
                && r->Ok_0.1@ == t,
{
    get_table(s, get_output_def, Ghost(|x: OutputDef, t: Seq<u8>| output_def(x, t)))
}

pub open spec fn tolerances(v: Seq<Option<TolerancePolicy>>, t: Seq<u8>) -> Seq<u8> {
    table(v, |x: Option<TolerancePolicy>, t: Seq<u8>| tolerance(x, t), t)
}

pub(super) fn put_tolerances(
    out: &mut Vec<u8>,
    v: &[Option<TolerancePolicy>],
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, tolerances(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(table);
    }
    let ghost f = |x: Option<TolerancePolicy>, t: Seq<u8>| tolerance(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: Option<TolerancePolicy>, t: Seq<u8>| tolerance(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + tolerances(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_tolerance(out, &v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_tolerances(s: &[u8]) -> (r: Result<
    (Vec<Option<TolerancePolicy>>, &[u8]),
    WireError,
>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == tolerances(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<Option<TolerancePolicy>>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] tolerances(v, t) ==> r is Ok && v == r->Ok_0.0@
                && r->Ok_0.1@ == t,
{
    get_table(s, get_tolerance, Ghost(|x: Option<TolerancePolicy>, t: Seq<u8>| tolerance(x, t)))
}

pub open spec fn accesses(v: Seq<Access>, t: Seq<u8>) -> Seq<u8> {
    table(v, |x: Access, t: Seq<u8>| access(x, t), t)
}

pub(super) fn put_accesses(out: &mut Vec<u8>, v: &[Access], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, accesses(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(table);
    }
    let ghost f = |x: Access, t: Seq<u8>| access(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: Access, t: Seq<u8>| access(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + accesses(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_access(out, v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_accesses(s: &[u8]) -> (r: Result<(Vec<Access>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == accesses(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<Access>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] accesses(v, t) ==> r is Ok && v == r->Ok_0.0@
                && r->Ok_0.1@ == t,
{
    get_table(s, get_access, Ghost(|x: Access, t: Seq<u8>| access(x, t)))
}

pub open spec fn protections(v: Seq<bool>, t: Seq<u8>) -> Seq<u8> {
    table(v, |x: bool, t: Seq<u8>| flag(x, t), t)
}

pub(super) fn put_protections(out: &mut Vec<u8>, v: &[bool], Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, protections(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(table);
    }
    let ghost f = |x: bool, t: Seq<u8>| flag(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: bool, t: Seq<u8>| flag(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + protections(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_flag(out, v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_protections(s: &[u8]) -> (r: Result<(Vec<bool>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == protections(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<bool>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] protections(v, t) ==> r is Ok && v
                == r->Ok_0.0@ && r->Ok_0.1@ == t,
{
    get_table(s, get_flag, Ghost(|x: bool, t: Seq<u8>| flag(x, t)))
}

} // verus!
