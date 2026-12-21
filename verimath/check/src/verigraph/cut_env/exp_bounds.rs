//! Signed exponential endpoints by range reduction, directed Taylor bounds,
//! repeated squaring, and a final reciprocal on the negative half-line.
use super::super::witness::*;
use super::directed::*;
use super::lemmas::*;
use super::order::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::exponential::*;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::positive::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::value as values;
use crate::numerics::exponential::exp_bounds;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn exp_bound(d: CoreDy, r: CoreValueRange) -> bool {
    let e = Cut::point(real_dy(d)).exp();
    &&& e.wf()
    &&& Cut::point(real_dy(r.lo)).le(e)
    &&& e.le(Cut::point(real_dy(r.hi)))
    &&& 0real < real_dy(r.lo) <= real_dy(r.hi)
}

fn nonnegative_exp(d: CoreDy, remaining: u32) -> (out: Option<CoreValueRange>)
    ensures
        out is Some ==> 0real <= real_dy(d) && exp_bound(d, out->Some_0),
    decreases remaining,
{
    if d.m < 0 {
        return None;
    }
    let ghost x = Cut::point(real_dy(d));
    proof {
        lemma_dy_nonneg_real(d);
        cuts::lemma_point(real_dy(d));
        lemma_exp(x);
    }
    if dy_le(d, core_dy_one()) {
        let r = exp_bounds(CoreValueRange { lo: d, hi: d }, 24)?;
        proof {
            limits::lemma_endpoints(x, real_dy(d));
            assert(x.nonnegative());
            lemma_cut_in_range_iff(x.exp(), real_dy(r.lo), real_dy(r.hi));
        }
        return Some(r);
    }
    if remaining == 0 || d.e == i64::MIN {
        return None;
    }
    let h = CoreDy { m: d.m, e: d.e - 1 };
    let r = nonnegative_exp(h, remaining - 1)?;
    let lo = mul_down(r.lo, r.lo)?;
    let hi = mul_up(r.hi, r.hi)?;
    let z = core_dy_zero();
    if !dy_lt(z, lo) {
        return None;
    }
    proof {
        lemma_dy_lt_real(z, lo);
        lemma_dy_zero_real();
        let a = real_dy(h);
        values::lemma_dy_scale(h);
        values::lemma_dy_scale(d);
        values::lemma_two_shift(h.e as int, 1);
        lemma2_to64();
        assert(real_dy(d) == a + a) by (nonlinear_arith)
            requires
                a == h.m as real * two(h.e as int),
                real_dy(d) == h.m as real * two(d.e as int),
                two(d.e as int) == 2real * two(h.e as int),
        ;
        let y = Cut::point(a);
        cuts::lemma_point(a);
        lemma_add_points(a, a);
        lemma_exp_add(y, y);
        lemma_exp(y);
        let e = y.exp();
        lemma_mul(e, e);
        let l = real_dy(r.lo);
        let u = real_dy(r.hi);
        cuts::lemma_point(l);
        mul_le(Cut::point(l), e, Cut::point(l), e);
        lemma_mul_points(l, l);
        limits::lemma_point_order(real_dy(lo), l * l);
        bound_product(e, e, u, u);
        limits::lemma_point_order(u * u, real_dy(hi));
        limits::lemma_point_order(real_dy(lo), real_dy(hi));
    }
    Some(CoreValueRange { lo, hi })
}

pub(super) fn exponential_at(d: CoreDy) -> (out: Option<CoreValueRange>)
    ensures
        out is Some ==> exp_bound(d, out->Some_0),
{
    // A signed 64-bit dyadic exponent limits the useful squaring depth.
    if d.m >= 0 {
        return nonnegative_exp(d, 63);
    }
    let p = opposite(d)?;
    let r = nonnegative_exp(p, 63)?;
    let one = core_dy_one();
    let lo = div_down(one, r.hi)?;
    let hi = div_up(one, r.lo)?;
    let z = core_dy_zero();
    if !dy_lt(z, lo) {
        return None;
    }
    proof {
        lemma_dy_zero_real();
        lemma_dy_one_real();
        lemma_dy_lt_real(z, lo);
        let x = Cut::point(real_dy(p));
        let e = x.exp();
        cuts::lemma_point(real_dy(p));
        lemma_add_points(real_dy(p), 0real);
        lemma_exp(x);
        lemma_exp_neg(x);
        lemma_reciprocal(e);
        lemma_inverse_order(e, real_dy(r.lo));
        lemma_inverse_order(e, real_dy(r.hi));
        lemma_cut_in_range_iff(e, real_dy(r.lo), real_dy(r.hi));
        lemma_cut_in_range_iff(e.reciprocal(), 1real / real_dy(r.hi), 1real / real_dy(r.lo));
        limits::lemma_point_order(real_dy(lo), 1real / real_dy(r.hi));
        limits::lemma_point_order(1real / real_dy(r.lo), real_dy(hi));
        limits::lemma_point_order(real_dy(lo), real_dy(hi));
    }
    Some(CoreValueRange { lo, hi })
}

} // verus!
