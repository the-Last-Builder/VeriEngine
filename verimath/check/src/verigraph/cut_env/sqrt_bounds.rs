//! Enclose roots with directed dyadic squares, preserving order on completed reals.
use super::super::witness::*;
use super::directed::*;
use super::lemmas::*;
use crate::model_proofs::analysis::root::*;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn root_order(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.nonnegative(),
        x.le(y),
        y.nonnegative(),
    ensures
        x.sqrt().wf(),
        y.sqrt().wf(),
        x.sqrt().nonnegative(),
        y.sqrt().nonnegative(),
        x.sqrt().le(y.sqrt()),
{
    lemma_sqrt(x);
    lemma_sqrt(y);
    assert forall|t: real| x.sqrt().above(t) implies y.sqrt().above(t) by {
        if t >= 0real {
            lemma_square_order(x.sqrt(), t);
            lemma_square_order(y.sqrt(), t);
        } else {
            assert(Cut::point(0real).above(t));
        }
    }
}

pub(super) proof fn root_lower(x: Cut, b: real)
    requires
        x.wf(),
        x.nonnegative(),
        b >= 0real,
        Cut::point(b * b).le(x),
    ensures
        x.sqrt().wf(),
        x.sqrt().nonnegative(),
        Cut::point(b).le(x.sqrt()),
{
    lemma_sqrt(x);
    assert forall|t: real| Cut::point(b).above(t) implies x.sqrt().above(t) by {
        if t >= 0real {
            lemma_square_order(x.sqrt(), t);
            assert(t * t < b * b) by (nonlinear_arith)
                requires
                    0real <= t < b,
            ;
            assert(Cut::point(b * b).above(t * t));
        } else {
            assert(Cut::point(0real).above(t));
        }
    }
}

pub(super) proof fn root_upper(x: Cut, b: real)
    requires
        x.wf(),
        x.nonnegative(),
        b >= 0real,
        x.le(Cut::point(b * b)),
    ensures
        x.sqrt().wf(),
        x.sqrt().nonnegative(),
        x.sqrt().le(Cut::point(b)),
{
    lemma_sqrt(x);
    lemma_square_order(x.sqrt(), b);
    assert(!Cut::point(b * b).above(b * b));
    crate::model_proofs::analysis::limits::lemma_endpoints(x.sqrt(), b);
}

fn bracket(d: CoreDy, lo: CoreDy, hi: CoreDy) -> (ok: bool)
    ensures
        ok ==> {
            let l = real_dy(lo);
            let h = real_dy(hi);
            &&& 0real <= l && 0real <= h
            &&& l * l <= real_dy(d) <= h * h
        },
{
    if lo.m < 0 || hi.m < 0 {
        return false;
    }
    let Some(l) = mul_up(lo, lo) else {
        return false;
    };
    let Some(h) = mul_down(hi, hi) else {
        return false;
    };
    if !dy_le(l, d) || !dy_le(d, h) {
        return false;
    }
    proof {
        lemma_dy_le_real(l, d);
        lemma_dy_le_real(d, h);
        lemma_dy_nonneg_real(lo);
        lemma_dy_nonneg_real(hi);
    }
    true
}

pub(super) fn root_at(d: CoreDy) -> (out: Option<CoreValueRange>)
    ensures
        out is Some ==> {
            let l = real_dy(out->Some_0.lo);
            let h = real_dy(out->Some_0.hi);
            &&& 0real <= l && 0real <= h
            &&& l * l <= real_dy(d) <= h * h
        },
{
    // A 127-bit positive mantissa contributes at most 64 bits to the root.
    let mut lo = core_dy_zero();
    let mut hi = CoreDy { m: 1, e: d.e / 2 + 65 };
    if !bracket(d, lo, hi) {
        return None;
    }
    let mut n = 0u32;
    while n < 128
        invariant
            0real <= real_dy(lo),
            0real <= real_dy(hi),
            real_dy(lo) * real_dy(lo) <= real_dy(d) <= real_dy(hi) * real_dy(hi),
        decreases 128 - n,
    {
        let mid = mul_down(add_up(lo, hi)?, CoreDy { m: 1, e: -1 })?;
        if mid.m < 0 {
            break;
        }
        let l = mul_up(mid, mid)?;
        let h = mul_down(mid, mid)?;
        let below = dy_le(l, d);
        let above = dy_le(d, h);
        proof {
            lemma_dy_nonneg_real(mid);
        }
        if below {
            proof {
                lemma_dy_le_real(l, d);
            }
            lo = mid;
        }
        if above {
            proof {
                lemma_dy_le_real(d, h);
            }
            hi = mid;
        }
        if above == below {
            break;
        }
        n += 1;
    }
    Some(CoreValueRange { lo, hi })
}

} // verus!
