use super::fields::*;
use crate::wire::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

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

proof fn push_item<T>(xs: Seq<T>, x: T, encode: spec_fn(T, Seq<u8>) -> Seq<u8>, t: Seq<u8>)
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

proof fn next_item<T>(xs: Seq<T>, i: int, encode: spec_fn(T, Seq<u8>) -> Seq<u8>, t: Seq<u8>)
    requires
        0 <= i < xs.len(),
    ensures
        items(xs.skip(i), encode, t) == encode(xs[i], items(xs.skip(i + 1), encode, t)),
{
    assert(xs.skip(i).skip(1) =~= xs.skip(i + 1));
}

#[verifier::opaque]
pub open spec fn axes(v: Seq<u32>, t: Seq<u8>) -> Seq<u8> {
    word(v.len() as u32, items(v, |x: u32, t: Seq<u8>| word(x, t), t))
}

fn put_axes(out: &mut Vec<u8>, v: &[u32], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, axes(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(axes);
    }
    let ghost f = |x: u32, t: Seq<u8>| word(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: u32, t: Seq<u8>| word(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + axes(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_word(out, v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

fn get_axes(s: &[u8]) -> (r: Result<(Vec<u32>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == axes(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<u32>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] axes(v, t) ==> r is Ok && v == r->Ok_0.0@
                && r->Ok_0.1@ == t,
{
    proof {
        reveal(axes);
    }
    let ghost f = |x: u32, t: Seq<u8>| word(x, t);
    let (n, body) = get_count(s)?;
    let mut rest = body;
    let mut out = Vec::<u32>::new();
    assert forall|v: Seq<u32>| #[trigger] v.skip(0) == v by {
        assert(v.skip(0) =~= v);
    }
    while out.len() < n
        invariant
            f == (|x: u32, t: Seq<u8>| word(x, t)),
            out@.len() <= n <= MAX_BYTES,
            s@ == word(n as u32, body@),
            body@ == items(out@, f, rest@),
            forall|v: Seq<u32>, t: Seq<u8>|
                v.len() <= MAX_BYTES && s@ == #[trigger] axes(v, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> v[j] == out@[j]
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<u32>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] axes(v, t) implies rest@ == word(
            v[prev.len() as int],
            items(v.skip(prev.len() as int + 1), f, t),
        ) by {
            next_item(v, prev.len() as int, f, t);
        }
        let (x, tail) = get_word(rest)?;
        proof {
            push_item(prev, x, f, tail@);
        }
        out.push(x);
        rest = tail;
    }
    assert forall|v: Seq<u32>, t: Seq<u8>|
        v.len() <= MAX_BYTES && s@ == #[trigger] axes(v, t) implies v == out@ && rest@ == t by {
        assert(v =~= out@);
    }
    Ok((out, rest))
}

pub open spec fn valid_param(v: CoreParamDecl) -> bool {
    v.name@.len() <= MAX_BYTES
}

pub open spec fn same_param(v: CoreParamDecl, w: CoreParamDecl) -> bool {
    &&& v.param_id == w.param_id
    &&& v.name@ == w.name@
    &&& v.kind == w.kind
}

#[verifier::opaque]
pub open spec fn param(v: CoreParamDecl, t: Seq<u8>) -> Seq<u8> {
    word(v.param_id, blob(v.name@, kind(v.kind, t)))
}

fn put_param(out: &mut Vec<u8>, v: &CoreParamDecl, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, param(*v, t), t, valid_param(*v), r.is_ok()),
{
    proof {
        reveal(param);
    }
    put_word(out, v.param_id, Ghost(blob(v.name@, kind(v.kind, t))))?;
    put_blob(out, &v.name, Ghost(kind(v.kind, t)))?;
    put_kind(out, v.kind, Ghost(t))
}

fn get_param(s: &[u8]) -> (r: Result<(CoreParamDecl, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_param(r->Ok_0.0) && s@ == param(r->Ok_0.0, r->Ok_0.1@),
        forall|v: CoreParamDecl, t: Seq<u8>|
            valid_param(v) && s@ == #[trigger] param(v, t) ==> r is Ok && same_param(v, r->Ok_0.0)
                && r->Ok_0.1@ == t,
{
    proof {
        reveal(param);
    }
    let (param_id, s) = get_word(s)?;
    let (name, s) = get_blob(s)?;
    let (kind, s) = get_kind(s)?;
    Ok((CoreParamDecl { param_id, name, kind }, s))
}

pub open spec fn valid_params(v: Seq<CoreParamDecl>) -> bool {
    &&& v.len() <= MAX_BYTES
    &&& forall|j: int| 0 <= j < v.len() ==> valid_param(v[j])
}

pub open spec fn same_params(v: Seq<CoreParamDecl>, w: Seq<CoreParamDecl>) -> bool {
    &&& v.len() == w.len()
    &&& forall|i: int| 0 <= i < v.len() ==> same_param(v[i], w[i])
}

#[verifier::opaque]
pub open spec fn params(v: Seq<CoreParamDecl>, t: Seq<u8>) -> Seq<u8> {
    word(v.len() as u32, items(v, |x: CoreParamDecl, t: Seq<u8>| param(x, t), t))
}

pub(super) fn put_params(out: &mut Vec<u8>, v: &[CoreParamDecl], Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, params(v@, t), t, valid_params(v@), r.is_ok()),
{
    proof {
        reveal(params);
    }
    let ghost f = |x: CoreParamDecl, t: Seq<u8>| param(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: CoreParamDecl, t: Seq<u8>| param(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + params(v@, t) == out@ + items(v@.skip(i as int), f, t),
            forall|j: int| 0 <= j < i ==> valid_param(v@[j]),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_param(out, &v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_params(s: &[u8]) -> (r: Result<(Vec<CoreParamDecl>, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_params(r->Ok_0.0@) && s@ == params(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<CoreParamDecl>, t: Seq<u8>|
            valid_params(v) && s@ == #[trigger] params(v, t) ==> r is Ok && same_params(
                v,
                r->Ok_0.0@,
            ) && r->Ok_0.1@ == t,
{
    proof {
        reveal(params);
    }
    let ghost f = |x: CoreParamDecl, t: Seq<u8>| param(x, t);
    let (n, body) = get_count(s)?;
    let mut rest = body;
    let mut out = Vec::<CoreParamDecl>::new();
    assert forall|v: Seq<CoreParamDecl>| #[trigger] v.skip(0) == v by {
        assert(v.skip(0) =~= v);
    }
    while out.len() < n
        invariant
            f == (|x: CoreParamDecl, t: Seq<u8>| param(x, t)),
            out@.len() <= n <= MAX_BYTES,
            s@ == word(n as u32, body@),
            body@ == items(out@, f, rest@),
            forall|j: int| 0 <= j < out@.len() ==> valid_param(out@[j]),
            forall|v: Seq<CoreParamDecl>, t: Seq<u8>|
                valid_params(v) && s@ == #[trigger] params(v, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> same_param(v[j], out@[j])
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<CoreParamDecl>, t: Seq<u8>|
            valid_params(v) && s@ == #[trigger] params(v, t) implies rest@ == param(
            v[prev.len() as int],
            items(v.skip(prev.len() as int + 1), f, t),
        ) by {
            next_item(v, prev.len() as int, f, t);
        }
        let (x, tail) = get_param(rest)?;
        proof {
            push_item(prev, x, f, tail@);
        }
        out.push(x);
        rest = tail;
    }
    Ok((out, rest))
}

pub open spec fn valid_tensor(v: CoreTensorMapDecl) -> bool {
    v.box_dims@.len() <= MAX_BYTES && v.elem_strides@.len() <= MAX_BYTES
}

pub open spec fn same_tensor(v: CoreTensorMapDecl, w: CoreTensorMapDecl) -> bool {
    &&& v.map_id == w.map_id
    &&& v.buf_id == w.buf_id
    &&& v.box_dims@ == w.box_dims@
    &&& v.elem_strides@ == w.elem_strides@
    &&& v.swizzle == w.swizzle
    &&& v.oob_zero == w.oob_zero
}

#[verifier::opaque]
pub open spec fn tensor(v: CoreTensorMapDecl, t: Seq<u8>) -> Seq<u8> {
    word(
        v.map_id,
        word(
            v.buf_id,
            axes(v.box_dims@, axes(v.elem_strides@, swizzle(v.swizzle, flag(v.oob_zero, t)))),
        ),
    )
}

fn put_tensor(out: &mut Vec<u8>, v: &CoreTensorMapDecl, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, tensor(*v, t), t, valid_tensor(*v), r.is_ok()),
{
    proof {
        reveal(tensor);
    }
    put_word(
        out,
        v.map_id,
        Ghost(
            word(
                v.buf_id,
                axes(v.box_dims@, axes(v.elem_strides@, swizzle(v.swizzle, flag(v.oob_zero, t)))),
            ),
        ),
    )?;
    put_word(
        out,
        v.buf_id,
        Ghost(axes(v.box_dims@, axes(v.elem_strides@, swizzle(v.swizzle, flag(v.oob_zero, t))))),
    )?;
    put_axes(
        out,
        &v.box_dims,
        Ghost(axes(v.elem_strides@, swizzle(v.swizzle, flag(v.oob_zero, t)))),
    )?;
    put_axes(out, &v.elem_strides, Ghost(swizzle(v.swizzle, flag(v.oob_zero, t))))?;
    put_swizzle(out, v.swizzle, Ghost(flag(v.oob_zero, t)))?;
    put_flag(out, v.oob_zero, Ghost(t))
}

fn get_tensor(s: &[u8]) -> (r: Result<(CoreTensorMapDecl, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_tensor(r->Ok_0.0) && s@ == tensor(r->Ok_0.0, r->Ok_0.1@),
        forall|v: CoreTensorMapDecl, t: Seq<u8>|
            valid_tensor(v) && s@ == #[trigger] tensor(v, t) ==> r is Ok && same_tensor(
                v,
                r->Ok_0.0,
            ) && r->Ok_0.1@ == t,
{
    proof {
        reveal(tensor);
    }
    let (map_id, s) = get_word(s)?;
    let (buf_id, s) = get_word(s)?;
    let (box_dims, s) = get_axes(s)?;
    let (elem_strides, s) = get_axes(s)?;
    let (swizzle, s) = get_swizzle(s)?;
    let (oob_zero, s) = get_flag(s)?;
    Ok((CoreTensorMapDecl { map_id, buf_id, box_dims, elem_strides, swizzle, oob_zero }, s))
}

pub open spec fn valid_tensor_maps(v: Seq<CoreTensorMapDecl>) -> bool {
    &&& v.len() <= MAX_BYTES
    &&& forall|j: int| 0 <= j < v.len() ==> valid_tensor(v[j])
}

pub open spec fn same_tensor_maps(v: Seq<CoreTensorMapDecl>, w: Seq<CoreTensorMapDecl>) -> bool {
    &&& v.len() == w.len()
    &&& forall|i: int| 0 <= i < v.len() ==> same_tensor(v[i], w[i])
}

#[verifier::opaque]
pub open spec fn tensor_maps(v: Seq<CoreTensorMapDecl>, t: Seq<u8>) -> Seq<u8> {
    word(v.len() as u32, items(v, |x: CoreTensorMapDecl, t: Seq<u8>| tensor(x, t), t))
}

pub(super) fn put_tensor_maps(
    out: &mut Vec<u8>,
    v: &[CoreTensorMapDecl],
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, tensor_maps(v@, t), t, valid_tensor_maps(v@), r.is_ok()),
{
    proof {
        reveal(tensor_maps);
    }
    let ghost f = |x: CoreTensorMapDecl, t: Seq<u8>| tensor(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: CoreTensorMapDecl, t: Seq<u8>| tensor(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + tensor_maps(v@, t) == out@ + items(v@.skip(i as int), f, t),
            forall|j: int| 0 <= j < i ==> valid_tensor(v@[j]),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_tensor(out, &v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_tensor_maps(s: &[u8]) -> (r: Result<(Vec<CoreTensorMapDecl>, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_tensor_maps(r->Ok_0.0@) && s@ == tensor_maps(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<CoreTensorMapDecl>, t: Seq<u8>|
            valid_tensor_maps(v) && s@ == #[trigger] tensor_maps(v, t) ==> r is Ok
                && same_tensor_maps(v, r->Ok_0.0@) && r->Ok_0.1@ == t,
{
    proof {
        reveal(tensor_maps);
    }
    let ghost f = |x: CoreTensorMapDecl, t: Seq<u8>| tensor(x, t);
    let (n, body) = get_count(s)?;
    let mut rest = body;
    let mut out = Vec::<CoreTensorMapDecl>::new();
    assert forall|v: Seq<CoreTensorMapDecl>| #[trigger] v.skip(0) == v by {
        assert(v.skip(0) =~= v);
    }
    while out.len() < n
        invariant
            f == (|x: CoreTensorMapDecl, t: Seq<u8>| tensor(x, t)),
            out@.len() <= n <= MAX_BYTES,
            s@ == word(n as u32, body@),
            body@ == items(out@, f, rest@),
            forall|j: int| 0 <= j < out@.len() ==> valid_tensor(out@[j]),
            forall|v: Seq<CoreTensorMapDecl>, t: Seq<u8>|
                valid_tensor_maps(v) && s@ == #[trigger] tensor_maps(v, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> same_tensor(v[j], out@[j])
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<CoreTensorMapDecl>, t: Seq<u8>|
            valid_tensor_maps(v) && s@ == #[trigger] tensor_maps(v, t) implies rest@ == tensor(
            v[prev.len() as int],
            items(v.skip(prev.len() as int + 1), f, t),
        ) by {
            next_item(v, prev.len() as int, f, t);
        }
        let (x, tail) = get_tensor(rest)?;
        proof {
            push_item(prev, x, f, tail@);
        }
        out.push(x);
        rest = tail;
    }
    Ok((out, rest))
}

pub open spec fn valid_shared(v: CoreSharedDecl) -> bool {
    v.name@.len() <= MAX_BYTES
}

pub open spec fn same_shared(v: CoreSharedDecl, w: CoreSharedDecl) -> bool {
    &&& v.region_id == w.region_id
    &&& v.name@ == w.name@
    &&& v.align_bytes == w.align_bytes
    &&& v.elem_bytes == w.elem_bytes
    &&& v.count == w.count
    &&& v.is_extern == w.is_extern
    &&& v.elem_kind == w.elem_kind
}

#[verifier::opaque]
pub open spec fn shared(v: CoreSharedDecl, t: Seq<u8>) -> Seq<u8> {
    word(
        v.region_id,
        blob(
            v.name@,
            word(
                v.align_bytes,
                word(v.elem_bytes, word(v.count, flag(v.is_extern, element(v.elem_kind, t)))),
            ),
        ),
    )
}

fn put_shared(out: &mut Vec<u8>, v: &CoreSharedDecl, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, shared(*v, t), t, valid_shared(*v), r.is_ok()),
{
    proof {
        reveal(shared);
    }
    put_word(
        out,
        v.region_id,
        Ghost(
            blob(
                v.name@,
                word(
                    v.align_bytes,
                    word(v.elem_bytes, word(v.count, flag(v.is_extern, element(v.elem_kind, t)))),
                ),
            ),
        ),
    )?;
    put_blob(
        out,
        &v.name,
        Ghost(
            word(
                v.align_bytes,
                word(v.elem_bytes, word(v.count, flag(v.is_extern, element(v.elem_kind, t)))),
            ),
        ),
    )?;
    put_word(
        out,
        v.align_bytes,
        Ghost(word(v.elem_bytes, word(v.count, flag(v.is_extern, element(v.elem_kind, t))))),
    )?;
    put_word(out, v.elem_bytes, Ghost(word(v.count, flag(v.is_extern, element(v.elem_kind, t)))))?;
    put_word(out, v.count, Ghost(flag(v.is_extern, element(v.elem_kind, t))))?;
    put_flag(out, v.is_extern, Ghost(element(v.elem_kind, t)))?;
    put_element(out, v.elem_kind, Ghost(t))
}

fn get_shared(s: &[u8]) -> (r: Result<(CoreSharedDecl, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_shared(r->Ok_0.0) && s@ == shared(r->Ok_0.0, r->Ok_0.1@),
        forall|v: CoreSharedDecl, t: Seq<u8>|
            valid_shared(v) && s@ == #[trigger] shared(v, t) ==> r is Ok && same_shared(
                v,
                r->Ok_0.0,
            ) && r->Ok_0.1@ == t,
{
    proof {
        reveal(shared);
    }
    let (region_id, s) = get_word(s)?;
    let (name, s) = get_blob(s)?;
    let (align_bytes, s) = get_word(s)?;
    let (elem_bytes, s) = get_word(s)?;
    let (count, s) = get_word(s)?;
    let (is_extern, s) = get_flag(s)?;
    let (elem_kind, s) = get_element(s)?;
    Ok(
        (
            CoreSharedDecl {
                region_id,
                name,
                align_bytes,
                elem_bytes,
                count,
                is_extern,
                elem_kind,
            },
            s,
        ),
    )
}

pub open spec fn valid_shared_regions(v: Seq<CoreSharedDecl>) -> bool {
    &&& v.len() <= MAX_BYTES
    &&& forall|j: int| 0 <= j < v.len() ==> valid_shared(v[j])
}

pub open spec fn same_shared_regions(v: Seq<CoreSharedDecl>, w: Seq<CoreSharedDecl>) -> bool {
    &&& v.len() == w.len()
    &&& forall|i: int| 0 <= i < v.len() ==> same_shared(v[i], w[i])
}

#[verifier::opaque]
pub open spec fn shared_regions(v: Seq<CoreSharedDecl>, t: Seq<u8>) -> Seq<u8> {
    word(v.len() as u32, items(v, |x: CoreSharedDecl, t: Seq<u8>| shared(x, t), t))
}

pub(super) fn put_shared_regions(
    out: &mut Vec<u8>,
    v: &[CoreSharedDecl],
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            shared_regions(v@, t),
            t,
            valid_shared_regions(v@),
            r.is_ok(),
        ),
{
    proof {
        reveal(shared_regions);
    }
    let ghost f = |x: CoreSharedDecl, t: Seq<u8>| shared(x, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: CoreSharedDecl, t: Seq<u8>| shared(x, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + shared_regions(v@, t) == out@ + items(v@.skip(i as int), f, t),
            forall|j: int| 0 <= j < i ==> valid_shared(v@[j]),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_shared(out, &v[i], Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_shared_regions(s: &[u8]) -> (r: Result<(Vec<CoreSharedDecl>, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_shared_regions(r->Ok_0.0@) && s@ == shared_regions(
            r->Ok_0.0@,
            r->Ok_0.1@,
        ),
        forall|v: Seq<CoreSharedDecl>, t: Seq<u8>|
            valid_shared_regions(v) && s@ == #[trigger] shared_regions(v, t) ==> r is Ok
                && same_shared_regions(v, r->Ok_0.0@) && r->Ok_0.1@ == t,
{
    proof {
        reveal(shared_regions);
    }
    let ghost f = |x: CoreSharedDecl, t: Seq<u8>| shared(x, t);
    let (n, body) = get_count(s)?;
    let mut rest = body;
    let mut out = Vec::<CoreSharedDecl>::new();
    assert forall|v: Seq<CoreSharedDecl>| #[trigger] v.skip(0) == v by {
        assert(v.skip(0) =~= v);
    }
    while out.len() < n
        invariant
            f == (|x: CoreSharedDecl, t: Seq<u8>| shared(x, t)),
            out@.len() <= n <= MAX_BYTES,
            s@ == word(n as u32, body@),
            body@ == items(out@, f, rest@),
            forall|j: int| 0 <= j < out@.len() ==> valid_shared(out@[j]),
            forall|v: Seq<CoreSharedDecl>, t: Seq<u8>|
                valid_shared_regions(v) && s@ == #[trigger] shared_regions(v, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> same_shared(v[j], out@[j])
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<CoreSharedDecl>, t: Seq<u8>|
            valid_shared_regions(v) && s@ == #[trigger] shared_regions(v, t) implies rest@
            == shared(v[prev.len() as int], items(v.skip(prev.len() as int + 1), f, t)) by {
            next_item(v, prev.len() as int, f, t);
        }
        let (x, tail) = get_shared(rest)?;
        proof {
            push_item(prev, x, f, tail@);
        }
        out.push(x);
        rest = tail;
    }
    Ok((out, rest))
}

pub(super) proof fn params_encoding(l: Seq<CoreParamDecl>, r: Seq<CoreParamDecl>, t: Seq<u8>)
    requires
        same_params(l, r),
    ensures
        valid_params(l) == valid_params(r),
        params(l, t) == params(r, t),
        items(l, |x: CoreParamDecl, s: Seq<u8>| param(x, s), t) == items(
            r,
            |x: CoreParamDecl, s: Seq<u8>| param(x, s),
            t,
        ),
    decreases l.len(),
{
    reveal(params);
    reveal(param);
    assert forall|i: int| 0 <= i < l.len() implies valid_param(l[i]) == valid_param(r[i]) by {
        assert(same_param(l[i], r[i]));
    }
    if l.len() > 0 {
        assert forall|i: int| 0 <= i < l.skip(1).len() implies same_param(
            l.skip(1)[i],
            r.skip(1)[i],
        ) by {
            assert(same_param(l[i + 1], r[i + 1]));
        }
        params_encoding(l.skip(1), r.skip(1), t);
    }
}

pub(super) proof fn tensor_maps_encoding(
    l: Seq<CoreTensorMapDecl>,
    r: Seq<CoreTensorMapDecl>,
    t: Seq<u8>,
)
    requires
        same_tensor_maps(l, r),
    ensures
        valid_tensor_maps(l) == valid_tensor_maps(r),
        tensor_maps(l, t) == tensor_maps(r, t),
        items(l, |x: CoreTensorMapDecl, s: Seq<u8>| tensor(x, s), t) == items(
            r,
            |x: CoreTensorMapDecl, s: Seq<u8>| tensor(x, s),
            t,
        ),
    decreases l.len(),
{
    reveal(tensor_maps);
    reveal(tensor);
    assert forall|i: int| 0 <= i < l.len() implies valid_tensor(l[i]) == valid_tensor(r[i]) by {
        assert(same_tensor(l[i], r[i]));
    }
    if l.len() > 0 {
        assert forall|i: int| 0 <= i < l.skip(1).len() implies same_tensor(
            l.skip(1)[i],
            r.skip(1)[i],
        ) by {
            assert(same_tensor(l[i + 1], r[i + 1]));
        }
        tensor_maps_encoding(l.skip(1), r.skip(1), t);
    }
}

pub(super) proof fn shared_regions_encoding(
    l: Seq<CoreSharedDecl>,
    r: Seq<CoreSharedDecl>,
    t: Seq<u8>,
)
    requires
        same_shared_regions(l, r),
    ensures
        valid_shared_regions(l) == valid_shared_regions(r),
        shared_regions(l, t) == shared_regions(r, t),
        items(l, |x: CoreSharedDecl, s: Seq<u8>| shared(x, s), t) == items(
            r,
            |x: CoreSharedDecl, s: Seq<u8>| shared(x, s),
            t,
        ),
    decreases l.len(),
{
    reveal(shared_regions);
    reveal(shared);
    assert forall|i: int| 0 <= i < l.len() implies valid_shared(l[i]) == valid_shared(r[i]) by {
        assert(same_shared(l[i], r[i]));
    }
    if l.len() > 0 {
        assert forall|i: int| 0 <= i < l.skip(1).len() implies same_shared(
            l.skip(1)[i],
            r.skip(1)[i],
        ) by {
            assert(same_shared(l[i + 1], r[i + 1]));
        }
        shared_regions_encoding(l.skip(1), r.skip(1), t);
    }
}

} // verus!
