//! Witnesses for integer index tensors. Reuse an allowed sentinel or
//! enumerate a contiguous representable interval in row-major order.
use super::super::integer::*;
use super::super::lemmas::*;
use super::construct::encode_int_val;
use super::eval::compute_shape_total_and_stride;
use super::lemmas::BufPattern;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(crate) open spec fn repeat(b: &BufferDecl, v: int) -> bool {
    match b.elem_invariant {
        Some(Uniqueness::UniqueExcept(s)) => v == s,
        None => true,
        _ => false,
    }
}

#[verifier::opaque]
pub(crate) open spec fn index_bits(b: &BufferDecl, sh: Shape, bits: int, p: Shape) -> int {
    let start = decode_int_bits(b.dtype, bits);
    if b.dtype.integer() && !repeat(b, start) {
        encode_int(b.dtype, start + offset(sh, p))
    } else {
        bits
    }
}

pub(super) open spec fn pattern_ok(b: &BufferDecl, sh: Shape, pat: BufPattern) -> bool {
    match pat {
        BufPattern::Const { bits, .. } => {
            let start = decode_int_bits(b.dtype, bits as int);
            &&& b.dtype is U32 || b.dtype is I32
            &&& b.dtype.finite(bits as int)
            &&& allowed(b.dtype, b.value_range, start)
            &&& repeat(b, start) || allowed(b.dtype, b.value_range, start + size(sh) - 1)
        },
        _ => false,
    }
}

pub(super) fn index_pattern(b: &BufferDecl, shape: &Vec<u64>, sh: Ghost<Shape>) -> (r: Option<
    BufPattern,
>)
    requires
        shape.len() > 0,
        sh@.len() == shape.len(),
        positive(sh@),
        forall|k: int| 0 <= k < shape.len() ==> sh@[k] == (#[trigger] shape@[k]) as int,
    ensures
        r is Some ==> {
            &&& pattern_ok(b, sh@, r->Some_0)
            &&& match r->Some_0 {
                BufPattern::Const { bits, val } => b.dtype.finite(bits as int) && b.dtype.decode(
                    bits as int,
                ) == real_dy(val) && input_bits_value_ok(b.dtype, bits as int, b.value_range),
                _ => false,
            }
        },
{
    let bound = index_range(b.dtype, b.value_range)?;
    let start = match b.elem_invariant {
        Some(Uniqueness::UniqueExcept(s)) if bound.lo <= s as i128 && s as i128 <= bound.hi => s,
        Some(_) => {
            proof {
                assert forall|k: int| 0 <= k < shape.len() implies (#[trigger] shape@[k]) > 0 by {
                    assert(sh@[k] > 0);
                }
            }
            let (n, _) = compute_shape_total_and_stride(shape, None, sh)?;
            if n > (bound.hi - bound.lo + 1) as u128 {
                return None;
            }
            bound.lo as i64
        },
        None => bound.lo as i64,
    };
    let (bits, val) = encode_int_val(b.dtype, start)?;
    proof {
        decode_index(b.dtype, bits as int);
        assert(decode_int_bits(b.dtype, bits as int) == start);
        assert(allowed(b.dtype, b.value_range, start as int));
        if !repeat(b, start as int) {
            assert(allowed(b.dtype, b.value_range, start as int + size(sh@) - 1));
        }
    }
    Some(BufPattern::Const { bits, val })
}

proof fn row_major(sh: Shape, p: Shape)
    requires
        positive(sh),
        inside(sh, p),
    ensures
        0 <= offset(sh, p) < size(sh),
        coord(sh, offset(sh, p)) == p,
    decreases sh.len(),
{
    if sh.len() == 0 {
        assert(coord(sh, offset(sh, p)) =~= p);
    } else {
        let tail = sh.skip(1);
        let q = p.skip(1);
        assert forall|k: int| 0 <= k < tail.len() implies #[trigger] tail[k] > 0 && 0
            <= #[trigger] q[k] < tail[k] by {
            assert(sh[k + 1] > 0 && 0 <= p[k + 1] < sh[k + 1]);
        }
        row_major(tail, q);
        lemma_coord_cons(sh[0], tail, p[0], offset(tail, q));
        assert(sh =~= seq![sh[0]] + tail);
        assert(p =~= seq![p[0]] + q);
    }
}

pub(super) proof fn valid_indices(b: &BufferDecl, sh: Shape, pat: BufPattern, t: BitTensor)
    requires
        positive(sh),
        pattern_ok(b, sh, pat),
        b.elem_invariant is Some,
        forall|p: Shape|
            inside(sh, p) ==> #[trigger] (t.at)(p) == index_bits(b, sh, pat->Const_bits as int, p),
    ensures
        elem_invariant_ok(b.elem_invariant->Some_0, b.dtype, t, sh),
        forall|p: Shape|
            inside(sh, p) ==> input_bits_value_ok(b.dtype, #[trigger] (t.at)(p), b.value_range),
{
    reveal(index_bits);
    let v = decode_int_bits(b.dtype, pat->Const_bits as int);
    assert forall|p: Shape| #![trigger (t.at)(p)] inside(sh, p) implies {
        let code = (t.at)(p);
        &&& input_bits_value_ok(b.dtype, code, b.value_range)
        &&& decode_int_bits(b.dtype, code) == if repeat(b, v) {
            v
        } else {
            v + offset(sh, p)
        }
        &&& coord(sh, offset(sh, p)) == p
    } by {
        row_major(sh, p);
        if repeat(b, v) {
            decode_index(b.dtype, pat->Const_bits as int);
        } else {
            assert(allowed(b.dtype, b.value_range, v + offset(sh, p)));
            encode_index(b.dtype, v + offset(sh, p));
        }
    }
}

} // verus!
