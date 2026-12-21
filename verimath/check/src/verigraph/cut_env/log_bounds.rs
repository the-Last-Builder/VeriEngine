//! Invert the directed exponential enclosure by monotone bisection.
use super::super::witness::*;
use super::directed::*;
use super::exp_bounds::*;
use super::lemmas::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::exponential::*;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::logarithm::*;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

spec fn contains_log(d: CoreDy, lo: CoreDy, hi: CoreDy) -> bool {
    let x = Cut::point(real_dy(d)).log();
    &&& x.wf()
    &&& Cut::point(real_dy(lo)).le(x)
    &&& x.le(Cut::point(real_dy(hi)))
}

fn bracket(d: CoreDy, k: i64) -> (out: Option<CoreValueRange>)
    requires
        0real < real_dy(d),
        0 <= k <= 62,
    ensures
        out is Some ==> contains_log(d, out->Some_0.lo, out->Some_0.hi),
    decreases 62 - k,
{
    let lo = CoreDy { m: -1, e: k };
    let hi = CoreDy { m: 1, e: k };
    let l = exponential_at(lo)?.hi;
    let h = exponential_at(hi)?.lo;
    if !dy_le(l, d) || !dy_le(d, h) {
        return if k < 62 {
            bracket(d, k + 1)
        } else {
            None
        };
    }
    proof {
        lemma_dy_le_real(l, d);
        lemma_dy_le_real(d, h);
        limits::lemma_point_order(real_dy(l), real_dy(d));
        limits::lemma_point_order(real_dy(d), real_dy(h));
        let x = Cut::point(real_dy(d));
        cuts::lemma_point(real_dy(d));
        cuts::lemma_point(real_dy(lo));
        cuts::lemma_point(real_dy(hi));
        lemma_exp_log(x);
        lemma_exp_order(Cut::point(real_dy(lo)), x.log());
        lemma_exp_order(x.log(), Cut::point(real_dy(hi)));
    }
    Some(CoreValueRange { lo, hi })
}

pub(super) fn logarithm_at(d: CoreDy) -> (out: Option<CoreValueRange>)
    ensures
        out is Some ==> {
            let x = Cut::point(real_dy(d)).log();
            &&& 0real < real_dy(d)
            &&& x.wf()
            &&& Cut::point(real_dy(out->Some_0.lo)).le(x)
            &&& x.le(Cut::point(real_dy(out->Some_0.hi)))
        },
{
    let z = core_dy_zero();
    if !dy_lt(z, d) {
        return None;
    }
    let ghost x = Cut::point(real_dy(d));
    proof {
        lemma_dy_zero_real();
        lemma_dy_lt_real(z, d);
        cuts::lemma_point(real_dy(d));
        lemma_exp_log(x);
    }
    let r = bracket(d, 7)?;
    let mut lo = r.lo;
    let mut hi = r.hi;
    let mut n = 0u32;
    while n < 64
        invariant
            0real < real_dy(d),
            x == Cut::point(real_dy(d)),
            x.wf(),
            x.log().exp() == x,
            contains_log(d, lo, hi),
        decreases 64 - n,
    {
        let mid = mul_down(add_up(lo, hi)?, CoreDy { m: 1, e: -1 })?;
        let b = exponential_at(mid)?;
        let below = dy_le(b.hi, d);
        let above = dy_le(d, b.lo);
        proof {
            cuts::lemma_point(real_dy(mid));
            lemma_exp_order(Cut::point(real_dy(mid)), x.log());
            lemma_exp_order(x.log(), Cut::point(real_dy(mid)));
        }
        if below {
            proof {
                lemma_dy_le_real(b.hi, d);
                limits::lemma_point_order(real_dy(b.hi), real_dy(d));
            }
            lo = mid;
        }
        if above {
            proof {
                lemma_dy_le_real(d, b.lo);
                limits::lemma_point_order(real_dy(d), real_dy(b.lo));
            }
            hi = mid;
        }
        // An overlapping exponential enclosure gives no direction of refinement.

        if below == above {
            break;
        }
        n += 1;
    }
    Some(CoreValueRange { lo, hi })
}

} // verus!
