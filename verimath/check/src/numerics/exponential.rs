//! Finite, outward-rounded enclosures of the nonnegative cut exponential.
use super::dyadic::*;
use super::rat::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::exponential::*;
use crate::model_proofs::analysis::series as series_proofs;
use crate::model_proofs::number as number_proofs;
use crate::model_proofs::opspec::exponential as exp_proofs;
use crate::model_proofs::opspec::value as value_proofs;
use crate::model_proofs::rounding as rounding_proofs;
use verimath_model::analysis::series::*;
use verimath_model::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::exponential::*;
use verimath_model::opspec::value::*;
use verimath_model::rounding::*;
use verimath_model::CoreValueRange;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

#[verifier::nonlinear]
proof fn lemma_integer(r: SpecRat)
    requires
        r.den == 1,
    ensures
        rat_real(r) == r.num as real,
{
}

spec fn directed(value: real, exact: real, up: bool) -> bool {
    if up {
        exact <= value
    } else {
        value <= exact
    }
}

fn add(a: CoreDy, b: CoreDy, up: bool) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => directed(real_dy(r), real_dy(a) + real_dy(b), up),
            None => true,
        },
{
    let sum = if up {
        dy_add_up(a, b)
    } else {
        dy_add_down(a, b)
    };
    proof {
        if let Some(r) = sum {
            lemma_dy_to_rat_wf(a);
            lemma_dy_to_rat_wf(b);
            rounding_proofs::lemma_rat_add(dy_to_rat(a), dy_to_rat(b));
            let s = rat_add(dy_to_rat(a), dy_to_rat(b));
            if up {
                rounding_proofs::lemma_rat_compare(s, dy_to_rat(r));
            } else {
                rounding_proofs::lemma_rat_compare(dy_to_rat(r), s);
            }
        }
    }
    sum
}

// Clear the positive factorial denominator before transporting the two
// rounding inequalities through t_k = x * t_{k-1} / k.
proof fn lemma_step(x: real, k: nat, prev: real, product: real, next: real, up: bool)
    requires
        x >= 0real,
        k > 0,
        directed(prev, term(x, (k - 1) as nat), up),
        directed(product, x * prev, up),
        directed(next * (k as real), product, up),
    ensures
        directed(next, term(x, k), up),
        poly(x, k) == poly(x, (k - 1) as nat) + term(x, k),
{
    let p = (k - 1) as nat;
    value_proofs::series_denominators_positive(p);
    let a = pow(x, p);
    let b = factorial(p);
    let n = k as real;
    assert(n * (x * a / (n * b)) == x * (a / b)) by (nonlinear_arith)
        requires
            n > 0real,
            b > 0real,
    ;
    assert(n * term(x, k) == x * term(x, p));
    if up {
        assert(term(x, k) <= next) by (nonlinear_arith)
            requires
                n > 0real,
                x >= 0real,
                term(x, p) <= prev,
                x * prev <= product <= next * n,
                n * term(x, k) == x * term(x, p),
        ;
    } else {
        assert(next <= term(x, k)) by (nonlinear_arith)
            requires
                n > 0real,
                x >= 0real,
                prev <= term(x, p),
                next * n <= product <= x * prev,
                n * term(x, k) == x * term(x, p),
        ;
    }
}

fn next_term(x: CoreDy, prev: CoreDy, k: i64, up: bool) -> (res: Option<CoreDy>)
    requires
        real_dy(x) >= 0real,
        k > 0,
        directed(real_dy(prev), term(real_dy(x), (k - 1) as nat), up),
    ensures
        match res {
            Some(r) => {
                let a = real_dy(x);
                &&& directed(real_dy(r), term(a, k as nat), up)
                &&& poly(a, k as nat) == poly(a, (k - 1) as nat) + term(a, k as nat)
            },
            None => true,
        },
{
    let product = if up {
        dy_mul_up(x, prev)
    } else {
        dy_mul_down(x, prev)
    };
    let p = match product {
        Some(p) => p,
        None => return None,
    };
    let d = core_dy_from_int(k);
    let quotient = if up {
        dy_div_up(p, d)
    } else {
        dy_div_down(p, d)
    };
    proof {
        if let Some(r) = quotient {
            lemma_dy_to_rat_wf(x);
            lemma_dy_to_rat_wf(prev);
            rounding_proofs::lemma_rat_mul(dy_to_rat(x), dy_to_rat(prev));
            rounding_proofs::lemma_rat_mul(dy_to_rat(r), dy_to_rat(d));
            let exact = rat_mul(dy_to_rat(x), dy_to_rat(prev));
            let scaled = rat_mul(dy_to_rat(r), dy_to_rat(d));
            if up {
                rounding_proofs::lemma_rat_compare(exact, dy_to_rat(p));
                rounding_proofs::lemma_rat_compare(dy_to_rat(p), scaled);
            } else {
                rounding_proofs::lemma_rat_compare(dy_to_rat(p), exact);
                rounding_proofs::lemma_rat_compare(scaled, dy_to_rat(p));
            }
            lemma_integer(dy_to_rat(d));
            assert(real_dy(d) == k as real);
            lemma_step(real_dy(x), k as nat, real_dy(prev), real_dy(p), real_dy(r), up);
        }
    }
    quotient
}

fn endpoint(x: CoreDy, degree: u32, up: bool) -> (res: Option<CoreDy>)
    requires
        real_dy(x) >= 0real,
    ensures
        match res {
            Some(r) => if up {
                upper(real_dy(x), degree as nat) <= real_dy(r)
            } else {
                real_dy(r) <= poly(real_dy(x), degree as nat)
            },
            None => true,
        },
{
    let mut t = core_dy_one();
    let mut sum = t;
    let mut i = 0u32;
    proof {
        series_proofs::lemma_linear_terms(real_dy(x));
        assert(term(real_dy(x), 0) == 1real);
    }
    while i < degree
        invariant
            real_dy(x) >= 0real,
            i <= degree,
            directed(real_dy(t), term(real_dy(x), i as nat), up),
            directed(real_dy(sum), poly(real_dy(x), i as nat), up),
        decreases degree - i,
    {
        i = i + 1;
        t =
        match next_term(x, t, i as i64, up) {
            Some(t) => t,
            None => return None,
        };
        sum =
        match add(sum, t, up) {
            Some(s) => s,
            None => return None,
        };
    }
    if !up {
        return Some(sum);
    }
    // The uniform geometric tail bound is twice the first omitted term.

    let tail = match next_term(x, t, degree as i64 + 1, true) {
        Some(t) => t,
        None => return None,
    };
    let twice = match add(tail, tail, true) {
        Some(t) => t,
        None => return None,
    };
    add(sum, twice, true)
}

fn tail_supported(x: CoreDy, degree: u32) -> (ok: bool)
    ensures
        ok == (2real * real_dy(x) <= (degree + 2) as real),
{
    let limit = CoreDy { m: degree as i128 + 2, e: -1 };
    proof {
        lemma_dy_to_rat_wf(x);
        number_proofs::lemma_dy_to_rat_def(limit);
        lemma2_to64();
        rounding_proofs::lemma_rat_compare(dy_to_rat(x), dy_to_rat(limit));
        assert(real_dy(limit) == (degree + 2) as real / 2real);
    }
    dy_le(x, limit)
}

// For inverse comparisons a single side of exp(1/d) suffices. Rounding
// the argument in that same direction is sound by monotonicity.
pub(super) fn exp_reciprocal_bound(d: CoreDy, degree: u32, up: bool) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => {
                let y = Cut::point(1real / real_dy(d)).exp();
                &&& real_dy(d) > 0real
                &&& y.wf()
                &&& if up {
                    !y.above(real_dy(r))
                } else {
                    !y.below(real_dy(r))
                }
            },
            None => true,
        },
{
    let one = core_dy_one();
    let quotient = if up {
        dy_div_up(one, d)
    } else {
        dy_div_down(one, d)
    };
    let t = match quotient {
        Some(t) => t,
        None => return None,
    };
    if up && !tail_supported(t, degree) {
        return None;
    }
    let ghost a = real_dy(d);
    let ghost q = real_dy(t);
    proof {
        lemma_dy_nonneg_iff(t);
        lemma_dy_nonneg_iff(d);
        lemma_integer(rat_zero());
        lemma_integer(rat_one());
        rounding_proofs::lemma_rat_compare(rat_zero(), dy_to_rat(d));
        rounding_proofs::lemma_rat_compare(rat_zero(), dy_to_rat(t));
        rounding_proofs::lemma_rat_mul(dy_to_rat(t), dy_to_rat(d));
        let scaled = rat_mul(dy_to_rat(t), dy_to_rat(d));
        if up {
            rounding_proofs::lemma_rat_compare(rat_one(), scaled);
            assert(1real / a <= q) by (nonlinear_arith)
                requires
                    a > 0real,
                    1real <= q * a,
            ;
        } else {
            rounding_proofs::lemma_rat_compare(scaled, rat_one());
            assert(q <= 1real / a) by (nonlinear_arith)
                requires
                    a > 0real,
                    q * a <= 1real,
            ;
        }
    }
    let res = endpoint(t, degree, up);
    proof {
        if let Some(r) = res {
            let x = Cut::point(1real / a);
            cut_proofs::lemma_point(1real / a);
            assert(1real / a > 0real) by (nonlinear_arith)
                requires
                    a > 0real,
            ;
            lemma_exp(x);
            if up {
                series_proofs::lemma_series_upper(x, q, degree as nat);
                assert(!Cut::point(upper(q, degree as nat)).above(real_dy(r)));
            } else {
                series_proofs::lemma_series_lower(x, q, degree as nat);
                if x.exp().below(real_dy(r)) {
                    let p = choose|p: real| p < real_dy(r) && !x.exp().above(p);
                    assert(Cut::point(poly(q, degree as nat)).above(p));
                }
            }
        }
    }
    res
}

proof fn lemma_enclose(x: Cut, a: real, b: real, n: nat, lo: real, hi: real)
    requires
        x.wf(),
        !x.below(a),
        !x.above(b),
        0real <= a <= b,
        2real * b <= (n + 2) as real,
        lo <= poly(a, n),
        upper(b, n) <= hi,
    ensures
        x.exp_nonnegative().wf(),
        !x.exp_nonnegative().below(lo),
        !x.exp_nonnegative().above(hi),
{
    assert forall|q: real| Cut::point(0real).above(q) implies #[trigger] x.above(q) by {
        assert(q < a);
    }
    series_proofs::lemma_exp_bounds(x, a, b, n);
    let y = x.exp_nonnegative();
    if y.below(lo) {
        let q = choose|q: real| q < lo && !y.above(q);
        assert(Cut::point(poly(a, n)).above(q));
    }
    assert(!Cut::point(upper(b, n)).above(hi));
}

/// Enclose exp on an ordered nonnegative interval. The requested degree is
/// used exactly. Return `None` if the tail condition `2 hi <= degree + 2`
/// fails, the input is invalid, or a directed operation runs out of capacity.
pub fn exp_bounds(input: CoreValueRange, degree: u32) -> (res: Option<CoreValueRange>)
    ensures
        match res {
            Some(out) => {
                &&& range_well_formed(input)
                &&& 0real <= real_dy(input.lo)
                &&& 2real * real_dy(input.hi) <= (degree + 2) as real
                &&& range_well_formed(out)
                &&& 1real <= real_dy(out.lo)
                &&& forall|x: Cut|
                    x.wf() && !x.below(real_dy(input.lo)) && !x.above(real_dy(input.hi)) ==> {
                        let y = #[trigger] x.exp_nonnegative();
                        &&& y.wf()
                        &&& !y.below(real_dy(out.lo))
                        &&& !y.above(real_dy(out.hi))
                    }
            },
            None => true,
        },
{
    if input.lo.m < 0 || !dy_le(input.lo, input.hi) || !tail_supported(input.hi, degree) {
        return None;
    }
    let ghost a = real_dy(input.lo);
    let ghost b = real_dy(input.hi);
    let ghost n = degree as nat;
    proof {
        lemma_dy_nonneg_iff(input.lo);
        lemma_dy_to_rat_wf(input.hi);
        lemma_integer(rat_zero());
        rounding_proofs::lemma_rat_compare(rat_zero(), dy_to_rat(input.lo));
        rounding_proofs::lemma_rat_compare(dy_to_rat(input.lo), dy_to_rat(input.hi));
        assert(0real <= a <= b);
    }
    let lower = match endpoint(input.lo, degree, false) {
        Some(l) => l,
        None => return None,
    };
    let one = core_dy_one();
    let lo = dy_max(one, lower);
    let hi = match endpoint(input.hi, degree, true) {
        Some(h) => h,
        None => return None,
    };
    proof {
        lemma_integer(dy_to_rat(one));
        rounding_proofs::lemma_rat_compare(dy_to_rat(one), dy_to_rat(lo));
        exp_proofs::poly_monotone(a, b, n, n);
        exp_proofs::poly_tail(b, n, n);
        assert forall|x: Cut| x.wf() && !x.below(a) && !x.above(b) implies {
            let y = #[trigger] x.exp_nonnegative();
            &&& y.wf()
            &&& !y.below(real_dy(lo))
            &&& !y.above(real_dy(hi))
        } by {
            lemma_enclose(x, a, b, n, real_dy(lo), real_dy(hi));
        }
    }
    Some(CoreValueRange { lo, hi })
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn point(x: CoreDy) -> CoreValueRange {
        CoreValueRange { lo: x, hi: x }
    }

    #[test]
    fn zero_and_low_degree_enclosures() {
        let one = core_dy_one();
        let zero = core_dy_zero();
        for degree in [0, 9] {
            let out = exp_bounds(point(zero), degree).unwrap();
            assert_eq!(dy_cmp(out.lo, one), 0);
            assert_eq!(dy_cmp(out.hi, one), 0);
        }
        let three = core_dy_from_int(3);
        let out = exp_bounds(point(one), 0).unwrap();
        assert_eq!(dy_cmp(out.lo, one), 0);
        assert_eq!(dy_cmp(out.hi, three), 0);
        let half = CoreDy { m: 1, e: -1 };
        let out = exp_bounds(CoreValueRange { lo: half, hi: one }, 1).unwrap();
        assert_eq!(dy_cmp(out.lo, CoreDy { m: 3, e: -1 }), 0);
        assert_eq!(dy_cmp(out.hi, three), 0);
    }

    #[test]
    fn invalid_ranges_and_insufficient_degree_fail_closed() {
        let one = core_dy_one();
        let two = core_dy_from_int(2);
        assert!(exp_bounds(CoreValueRange { lo: two, hi: one }, 9).is_none());
        assert!(exp_bounds(
            CoreValueRange {
                lo: core_dy_from_int(-1),
                hi: one
            },
            9
        )
        .is_none());
        assert!(exp_bounds(point(two), 1).is_none());
        assert!(exp_bounds(point(core_dy_from_int(i64::MAX)), u32::MAX).is_none());
    }

    #[test]
    fn degree_nine_separates_log_two_reciprocal_rounding_boundaries() {
        let num = core_dy_from_int(16_777_216);
        let left = dy_div_up(num, core_dy_from_int(24_204_407)).unwrap();
        let right = dy_div_down(num, core_dy_from_int(24_204_405)).unwrap();
        let two = core_dy_from_int(2);
        assert!(dy_lt(exp_bounds(point(left), 9).unwrap().hi, two));
        assert!(dy_lt(two, exp_bounds(point(right), 9).unwrap().lo));
    }
}
