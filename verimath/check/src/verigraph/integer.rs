//! Exact signed and unsigned index ranges. Dyadic endpoints need not be integers.
use super::error_prop::AbsInt;
use crate::model_proofs::opspec::value::*;
use crate::model_proofs::rounding::*;
use crate::numerics::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn integer_dy(d: CoreDy)
    requires
        d.e == 0,
    ensures
        real_dy(d) == d.m as real,
{
    lemma2_to64();
    lemma_dy_scale(d);
    assert(real_dy(d) == d.m as real) by (nonlinear_arith)
        requires
            two(0) == 1real,
            real_dy(d) == (d.m as real) * two(0),
    ;
}

pub(super) proof fn decode_index(t: Storage, bits: int)
    requires
        t is U32 || t is I32,
        t.finite(bits),
    ensures
        int_representable(t, decode_int_bits(t, bits)),
        t.decode(bits) == decode_int_bits(t, bits) as real,
        encode_int(t, decode_int_bits(t, bits)) == bits,
{
    lemma2_to64();
    lemma2_to64_rest();
}

pub(super) proof fn encode_index(t: Storage, v: int)
    requires
        t is U32 || t is I32,
        int_representable(t, v),
    ensures
        t.finite(encode_int(t, v)),
        t.decode(encode_int(t, v)) == v as real,
        decode_int_bits(t, encode_int(t, v)) == v,
{
    lemma2_to64();
    lemma2_to64_rest();
}

/// Find the first representable integer at or above the lower endpoint,
/// or strictly beyond the upper endpoint. The sentinel is one past the range.
fn boundary(d: CoreDy, upper: bool, first: i64, end: i64) -> (n: i64)
    requires
        -2147483648int <= first < end <= 4294967296int,
    ensures
        first <= n <= end,
        n > first ==> if upper {
            real_dy(d) >= (n - 1) as real
        } else {
            ((n - 1) as real) < real_dy(d)
        },
        n < end ==> if upper {
            (n as real) > real_dy(d)
        } else {
            n as real >= real_dy(d)
        },
{
    let mut lo = first;
    let mut hi = end;
    while lo < hi
        invariant
            -2147483648int <= first <= lo <= hi <= end <= 4294967296int,
            lo > first ==> if upper {
                real_dy(d) >= (lo - 1) as real
            } else {
                ((lo - 1) as real) < real_dy(d)
            },
            hi < end ==> if upper {
                (hi as real) > real_dy(d)
            } else {
                hi as real >= real_dy(d)
            },
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        let x = core_dy_from_int(mid);
        proof {
            integer_dy(x);
            lemma_dy_to_rat_wf(x);
            lemma_dy_to_rat_wf(d);
            lemma_rat_compare(dy_to_rat(d), dy_to_rat(x));
            lemma_rat_compare(dy_to_rat(x), dy_to_rat(d));
        }
        if (upper && dy_le(x, d)) || (!upper && !dy_le(d, x)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

pub(super) open spec fn allowed(t: Storage, range: Option<CoreValueRange>, v: int) -> bool {
    int_representable(t, v) && match range {
        Some(r) => real_dy(r.lo) <= (v as real) <= real_dy(r.hi),
        None => true,
    }
}

pub(super) fn index_range(t: Storage, range: Option<CoreValueRange>) -> (out: Option<AbsInt>)
    ensures
        out is Some ==> {
            let r = out->Some_0;
            &&& t is U32 || t is I32
            &&& -2147483648int <= r.lo <= r.hi <= 4294967295int
            &&& forall|i: int| #[trigger] allowed(t, range, i) == (r.lo <= i <= r.hi)
        },
{
    let (first, end) = match t {
        Storage::I32 => (-2147483648i64, 2147483648i64),
        Storage::U32 => (0i64, 4294967296i64),
        _ => return None,
    };
    let (lo, limit) = match range {
        Some(v) => (boundary(v.lo, false, first, end), boundary(v.hi, true, first, end)),
        None => (first, end),
    };
    if lo >= limit {
        return None;
    }
    Some(AbsInt { lo: lo as i128, hi: (limit - 1) as i128 })
}

} // verus!
