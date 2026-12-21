//! A range and an optional uniqueness invariant are independent premises.
//! To exhibit an input, use the exempt value if it is in range, otherwise
//! enumerate distinct U32 words in contiguous storage order.
use super::*;

verus! {

pub open spec fn exempt(b: &BufferDecl) -> Option<int> {
    let r = b.value_range->Some_0;
    match b.elem_invariant {
        Some(Uniqueness::UniqueExcept(k)) if r.lo.m <= k <= r.hi.m => Some(k as int),
        _ => None,
    }
}

pub open spec fn possible(b: &BufferDecl, hi: u64) -> bool {
    let r = b.value_range->Some_0;
    &&& b.dtype is U32 && b.value_range is Some
    &&& r.lo.e == 0 && r.hi.e == 0 && 0 <= r.lo.m <= r.hi.m <= u32::MAX
    &&& exempt(b) is None ==> domain::usable(b, hi, (r.hi.m - r.lo.m + 1) as u64)
}

pub open spec fn word(b: &BufferDecl, sh: Shape, p: Shape) -> int {
    if b.elem_invariant is None {
        domain::sample(b)
    } else if let Some(k) = exempt(b) {
        k
    } else {
        b.value_range->Some_0.lo.m + offset(sh, p)
    }
}

pub open spec fn tensor(b: &BufferDecl, sh: Shape) -> BitTensor {
    BitTensor { dims: sh, defined: true, at: |p: Shape| word(b, sh, p) }
}

proof fn distinct(b: &BufferDecl, sh: Shape, p: Shape, q: Shape)
    requires
        b.elem_invariant is Some,
        b.dtype is U32,
        inside(sh, p),
        inside(sh, q),
        p != q,
    ensures
        exempt(b) is Some ==> word(b, sh, p) == exempt(b)->Some_0,
        exempt(b) is None ==> word(b, sh, p) != word(b, sh, q),
{
    binding::coordinates(sh, p);
    binding::coordinates(sh, q);
}

pub proof fn realize(b: &BufferDecl, hi: u64, dims: spec_fn(u32) -> int)
    requires
        domain::admissible(b, hi),
        1 <= dims(0) <= hi,
    ensures
        ({
            let sh = shape(b.shape@, dims);
            let t = tensor(b, sh);
            &&& forall|p: Shape|
                inside(sh, p) ==> input_bits_value_ok(b.dtype, #[trigger] (t.at)(p), b.value_range)
            &&& b.elem_invariant is Some ==> elem_invariant_ok(
                b.elem_invariant->Some_0,
                b.dtype,
                t,
                sh,
            )
        }),
{
    let sh = shape(b.shape@, dims);
    let t = tensor(b, sh);
    assert forall|p: Shape| inside(sh, p) implies input_bits_value_ok(
        b.dtype,
        #[trigger] (t.at)(p),
        b.value_range,
    ) by {
        if b.elem_invariant is Some {
            let r = b.value_range->Some_0;
            domain::integer_range(r);
            binding::coordinates(sh, p);
            if exempt(b) is None {
                assert(size(sh) <= r.hi.m - r.lo.m + 1);
            }
            assert(r.lo.m <= word(b, sh, p) <= r.hi.m);
            domain::u32_value(word(b, sh, p));
        }
    }
    if b.elem_invariant is Some {
        assert forall|p: Shape, q: Shape|
            inside(sh, p) && inside(sh, q) && p != q implies #[trigger] (t.at)(p) != #[trigger] (
        t.at)(q) || (exempt(b) is Some && (t.at)(p) == exempt(b)->Some_0) by {
            distinct(b, sh, p, q);
        }
        assert(elem_invariant_ok(b.elem_invariant->Some_0, b.dtype, t, sh));
    }
}

} // verus!
