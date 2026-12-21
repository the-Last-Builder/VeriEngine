//! A single symbolic row count and contiguous row-major tensors. Check
//! addressability at the largest legal extent and construct an input at
//! the smallest extent. Integer bounds are on decoded words.
use super::*;
use vstd::arithmetic::mul::*;
use vstd::arithmetic::power2::*;

verus! {

pub open spec fn usable(b: &BufferDecl, hi: u64, capacity: u64) -> bool {
    forall|d: spec_fn(u32) -> int|
        1 <= d(0) <= hi ==> {
            let sh = #[trigger] shape(b.shape@, d);
            &&& positive(sh)
            &&& size(sh) <= capacity
        }
}

fn fits(b: &BufferDecl, hi: u64, capacity: u64) -> (ok: bool)
    requires
        1 <= hi <= u32::MAX,
    ensures
        ok ==> usable(b, hi, capacity),
{
    let mut i = b.shape.len();
    let mut total = 1u64;
    while i > 0
        invariant
            1 <= hi <= u32::MAX,
            i <= b.shape@.len(),
            1 <= total <= 4294967296,
            forall|d: spec_fn(u32) -> int|
                1 <= d(0) <= hi ==> {
                    let sh = (#[trigger] shape(b.shape@, d)).skip(i as int);
                    &&& positive(sh)
                    &&& size(sh) <= total
                },
        decreases i,
    {
        let n = match b.shape[i - 1] {
            Extent::Dim { dim_id: 0 } => hi,
            Extent::Const { val } if val > 0 && val <= u32::MAX as u64 => val,
            _ => return false,
        };
        assert(total * n <= u64::MAX) by (nonlinear_arith)
            requires
                1 <= total <= 4294967296,
                1 <= n <= 4294967295,
        ;
        if total * n > 4294967296 {
            return false;
        }
        proof {
            assert forall|d: spec_fn(u32) -> int| 1 <= d(0) <= hi implies {
                let sh = (#[trigger] shape(b.shape@, d)).skip(i - 1);
                &&& positive(sh)
                &&& size(sh) <= total * n
            } by {
                let sh = shape(b.shape@, d);
                let tail = sh.skip(i as int);
                let curr = sh.skip(i - 1);
                assert(curr.skip(1) =~= tail);
                assert(1 <= curr[0] <= n);
                assert forall|j: int| 0 <= j < curr.len() implies #[trigger] curr[j] > 0 by {
                    if j > 0 {
                        assert(tail[j - 1] == curr[j]);
                    }
                }
                lemma_mul_inequality(curr[0], n as int, size(tail) as int);
                lemma_mul_inequality(size(tail) as int, total as int, n as int);
                lemma_mul_is_commutative(size(tail) as int, n as int);
                lemma_mul_is_commutative(total as int, n as int);
            }
            lemma_mul_strictly_positive(total as int, n as int);
        }
        total *= n;
        i -= 1;
    }
    if total > capacity {
        return false;
    }
    proof {
        assert forall|d: spec_fn(u32) -> int| 1 <= d(0) <= hi implies {
            let sh = #[trigger] shape(b.shape@, d);
            &&& positive(sh)
            &&& size(sh) <= capacity
        } by {
            assert(shape(b.shape@, d).skip(0) =~= shape(b.shape@, d));
        }
    }
    true
}

pub open spec fn sample(b: &BufferDecl) -> int {
    match b.value_range {
        Some(r) if b.dtype is U32 => r.lo.m as int,
        _ => 0,
    }
}

pub proof fn integer_range(r: CoreValueRange)
    requires
        r.lo.e == 0,
        r.hi.e == 0,
    ensures
        real_dy(r.lo) == r.lo.m as real,
        real_dy(r.hi) == r.hi.m as real,
{
    verimath_check::model_proofs::opspec::value::lemma_dy_scale(r.lo);
    verimath_check::model_proofs::opspec::value::lemma_dy_scale(r.hi);
    reveal(vstd::arithmetic::power::pow);
    assert(two(0) == 1real) by (compute);
}

pub proof fn zero(d: Storage)
    requires
        element::supported(d),
    ensures
        d.finite(0),
        d.decode(0) == 0real,
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::Bf16.finite(0) && Storage::Bf16.decode(0) == 0real) by (compute);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
}

pub proof fn u32_value(i: int)
    requires
        0 <= i <= u32::MAX,
    ensures
        Storage::U32.finite(i),
        Storage::U32.decode(i) == i as real,
{
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(32) == 4294967296) by (compute_only);
}

pub open spec fn admissible(b: &BufferDecl, hi: u64) -> bool {
    &&& usable(b, hi, 4294967296)
    &&& b.elem_invariant is Some ==> samples::possible(b, hi)
    &&& input_bits_value_ok(b.dtype, sample(b), b.value_range)
}

pub(super) fn check(b: &BufferDecl, hi: u64) -> (ok: bool)
    requires
        1 <= hi <= u32::MAX,
    ensures
        ok ==> admissible(b, hi),
{
    let mut capacity = 4294967296u64;
    if let Some(r) = b.value_range {
        if r.lo.e != 0 || r.hi.e != 0 || r.lo.m > r.hi.m {
            return false;
        }
        proof {
            integer_range(r);
        }
    }
    match b.dtype {
        Storage::U32 => {
            let Some(r) = b.value_range else {
                return false;
            };
            if r.lo.m < 0 || r.hi.m > u32::MAX as i128 {
                return false;
            }
            if b.elem_invariant.is_some() {
                let repeated = match b.elem_invariant {
                    Some(Uniqueness::UniqueExcept(k)) => r.lo.m <= k as i128 && (k as i128)
                        <= r.hi.m,
                    _ => false,
                };
                if !repeated {
                    capacity = (r.hi.m - r.lo.m + 1) as u64;
                }
            }
            proof {
                u32_value(r.lo.m as int);
            }
        },
        Storage::F32 | Storage::Bf16 => {
            if b.elem_invariant.is_some() {
                return false;
            }
            if let Some(r) = b.value_range {
                if r.lo.m > 0 || r.hi.m < 0 {
                    return false;
                }
            }
            proof {
                zero(b.dtype);
            }
        },
        _ => return false,
    }
    fits(b, hi, capacity)
}

pub open spec fn bounded(b: &BufferDecl, lo: int, hi: int) -> bool {
    &&& b.value_range is Some
    &&& (lo as real) <= real_dy(b.value_range->Some_0.lo)
    &&& real_dy(b.value_range->Some_0.hi) <= hi as real
}

pub fn range(b: &BufferDecl, lo: i128, hi: i128) -> (ok: bool)
    ensures
        ok ==> bounded(b, lo as int, hi as int),
{
    let Some(r) = b.value_range else {
        return false;
    };
    if r.lo.e != 0 || r.hi.e != 0 {
        return false;
    }
    proof {
        integer_range(r);
    }
    lo <= r.lo.m && r.hi.m <= hi
}

pub proof fn read(h: Grid, x: Location, lo: int, hi: int)
    requires
        h.bound(),
        h.valid(x),
        readable_buffer(&h.s, x.b as int),
        bounded(&h.s.domain.buffers@[x.b as int], lo, hi),
    ensures
        buffer_dtype_at(&h.s, x.b as int).finite(h.old(x)),
        (lo as real) <= buffer_dtype_at(&h.s, x.b as int).decode(h.old(x)) <= hi as real,
        buffer_dtype_at(&h.s, x.b as int) is U32 ==> lo <= h.old(x) <= hi,
{
    hide(well_formed);
    assert(buffer_input_ok(&h.s, &h.inp, x.b as int));
    assert(h.old(x) == ((h.inp.tensors)(x.b).at)(x.p));
}

} // verus!
