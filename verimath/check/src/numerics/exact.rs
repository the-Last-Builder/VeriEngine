//! Exact dyadic coefficients. Arithmetic succeeds only when both directed bounds
//! exist and represent the same real, not necessarily the same mantissa and scale.
use super::dyadic::*;
use super::rat::*;
use crate::model_proofs::rounding as rounding_proofs;
use verimath_model::opspec::value::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_dy_order(a: CoreDy, b: CoreDy)
    ensures
        rat_le(dy_to_rat(a), dy_to_rat(b)) <==> real_dy(a) <= real_dy(b),
        rat_lt(dy_to_rat(a), dy_to_rat(b)) <==> real_dy(a) < real_dy(b),
{
    lemma_dy_to_rat_wf(a);
    lemma_dy_to_rat_wf(b);
    rounding_proofs::lemma_rat_compare(dy_to_rat(a), dy_to_rat(b));
}

pub proof fn lemma_dy_eq(a: CoreDy, b: CoreDy)
    ensures
        rat_eq(dy_to_rat(a), dy_to_rat(b)) <==> real_dy(a) == real_dy(b),
{
    lemma_dy_order(a, b);
    lemma_rat_order_props(dy_to_rat(a), dy_to_rat(b));
}

pub fn cmp(a: CoreDy, b: CoreDy) -> (ord: i8)
    ensures
        ord == -1 || ord == 0 || ord == 1,
        ord == -1 <==> real_dy(a) < real_dy(b),
        ord == 0 <==> real_dy(a) == real_dy(b),
        ord == 1 <==> real_dy(a) > real_dy(b),
{
    proof {
        lemma_dy_eq(a, b);
        lemma_dy_order(a, b);
    }
    dy_cmp(a, b)
}

proof fn lemma_singleton(lo: CoreDy, hi: CoreDy, x: SpecRat)
    requires
        rat_wf(dy_to_rat(lo)),
        rat_wf(dy_to_rat(hi)),
        rat_wf(x),
        rat_le(dy_to_rat(lo), x),
        rat_le(x, dy_to_rat(hi)),
        real_dy(lo) == real_dy(hi),
    ensures
        real_dy(lo) == rat_real(x),
{
    rounding_proofs::lemma_rat_compare(dy_to_rat(lo), x);
    rounding_proofs::lemma_rat_compare(x, dy_to_rat(hi));
}

pub fn add(a: CoreDy, b: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(d) => real_dy(d) == real_dy(a) + real_dy(b),
            None => true,
        },
{
    let lo = match dy_add_down(a, b) {
        Some(d) => d,
        None => return None,
    };
    let hi = match dy_add_up(a, b) {
        Some(d) => d,
        None => return None,
    };
    if cmp(lo, hi) != 0 {
        return None;
    }
    proof {
        lemma_dy_to_rat_wf(a);
        lemma_dy_to_rat_wf(b);
        rounding_proofs::lemma_rat_add(dy_to_rat(a), dy_to_rat(b));
        lemma_singleton(lo, hi, rat_add(dy_to_rat(a), dy_to_rat(b)));
    }
    Some(lo)
}

pub fn mul(a: CoreDy, b: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(d) => real_dy(d) == real_dy(a) * real_dy(b),
            None => true,
        },
{
    let lo = match dy_mul_down(a, b) {
        Some(d) => d,
        None => return None,
    };
    let hi = match dy_mul_up(a, b) {
        Some(d) => d,
        None => return None,
    };
    if cmp(lo, hi) != 0 {
        return None;
    }
    proof {
        lemma_dy_to_rat_wf(a);
        lemma_dy_to_rat_wf(b);
        rounding_proofs::lemma_rat_mul(dy_to_rat(a), dy_to_rat(b));
        lemma_singleton(lo, hi, rat_mul(dy_to_rat(a), dy_to_rat(b)));
    }
    Some(lo)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn dy(m: i128, e: i64) -> CoreDy {
        CoreDy { m, e }
    }

    #[test]
    fn signed_coefficients_and_scaled_equality() {
        let one = dy(1, 0);
        let half_ulp = dy(1, -24);
        let zero = dy(0, 73);
        assert_eq!(cmp(one, dy(8, -3)), 0);
        assert_eq!(cmp(dy(-6, -1), dy(-3, 0)), 0);
        assert_eq!(cmp(dy(-1, -149), zero), -1);
        assert_eq!(cmp(half_ulp, zero), 1);
        assert_eq!(cmp(add(one, half_ulp).unwrap(), dy(16_777_217, -24)), 0);
        assert_eq!(cmp(add(one, dy(-4, -2)).unwrap(), zero), 0);
        assert_eq!(cmp(mul(dy(-3, -125), half_ulp).unwrap(), dy(-3, -149)), 0);
        assert_eq!(cmp(mul(dy(-2, 0), dy(-1, -1)).unwrap(), one), 0);
        assert_eq!(cmp(mul(zero, half_ulp).unwrap(), dy(0, 0)), 0);
    }

    #[test]
    fn rejects_rounding_and_exponent_overflow() {
        assert!(add(dy(1, 0), dy(1, -1000)).is_none());
        let wide = dy((1 << 70) + 1, 0);
        assert!(mul(wide, wide).is_none());
        assert!(mul(dy(1, i64::MAX), dy(1, 1)).is_none());
        assert!(mul(dy(1, i64::MIN), dy(1, -1)).is_none());
    }
}
