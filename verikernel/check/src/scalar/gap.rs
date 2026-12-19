//! Exclude every finite F32 result from a closed dyadic error budget.
use super::rounding::decode_f32;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

// Round the budget outwards: an inexact endpoint can only make the search
// inconclusive. The interval must miss zero, which is itself representable.
fn bounds(x: CoreDy, tol: CoreDy) -> (res: Option<(CoreDy, CoreDy)>)
    ensures
        res is Some ==> 0real <= real_dy(tol),
        res is Some ==> 0real < real_dy(res->Some_0.0) <= abs(real_dy(x)) - real_dy(tol),
        res is Some ==> abs(real_dy(x)) + real_dy(tol) <= real_dy(res->Some_0.1),
{
    let zero = core_dy_zero();
    proof {
        lemma_rat_abs(rat_zero());
        assert(real_dy(zero) == 0real);
    }
    if exact::cmp(tol, zero) < 0 {
        return None;
    }
    let mag = dy_abs(x)?;
    let lower = dy_sub_down(mag, tol)?;
    if exact::cmp(lower, zero) <= 0 {
        return None;
    }
    let upper = dy_add_up(mag, tol)?;
    proof {
        let a = dy_to_rat(mag);
        let r = dy_to_rat(tol);
        let ax = rat_abs(dy_to_rat(x));
        lemma_dy_to_rat_wf(x);
        lemma_rat_abs(dy_to_rat(x));
        lemma_rat_order_props(a, ax);
        lemma_rat_compare(a, ax);
        assert(real_dy(mag) == abs(real_dy(x)));
        lemma_dy_to_rat_wf(tol);
        lemma_rat_sub(a, r);
        lemma_rat_compare(dy_to_rat(lower), rat_sub(a, r));
        lemma_rat_add(a, r);
        lemma_rat_compare(rat_add(a, r), dy_to_rat(upper));
    }
    Some((lower, upper))
}

// Removing the sign preserves magnitude. Adjacent nonnegative codes leave no
// third possibility, and reflecting a word across zero cannot close the gap.
proof fn lemma_outside(b: int, lo: int, hi: int, x: real, r: real)
    requires
        Storage::F32.finite(b),
        0 <= lo < hi <= 0x7f800000,
        hi == lo + 1,
        Storage::F32.decode(lo) < abs(x) - r,
        hi < 0x7f800000 ==> Storage::F32.decode(hi) > abs(x) + r,
    ensures
        abs(Storage::F32.decode(b) - x) > r,
{
    let t = Storage::F32;
    let c = b % t.sign_bit();
    lemma_layout(b);
    lemma_layout(c);
    lemma_significand(c);
    assert(t.decode(c) == abs(t.decode(b)));
    if c <= lo {
        lemma_layout(lo);
        lemma_significand(lo);
        if c < lo {
            lemma_f32_magnitude_order(c, lo);
        }
    } else {
        lemma_layout(hi);
        if hi < c {
            lemma_f32_magnitude_order(hi, c);
        }
    }
}

/// Success rules out the budget independently of which finite word is chosen.
/// False also covers arithmetic limits; it does not certify feasibility.
pub fn excludes(x: CoreDy, tol: CoreDy) -> (ok: bool)
    ensures
        ok ==> 0real <= real_dy(tol),
        ok ==> forall|b: int| #[trigger]
            Storage::F32.finite(b) ==> abs(Storage::F32.decode(b) - real_dy(x)) > real_dy(tol),
{
    let (lower, upper) = match bounds(x, tol) {
        Some(pair) => pair,
        None => return false,
    };
    proof {
        lemma_zero(false);
    }
    let mut lo = 0u32;
    // One past the largest finite code, never decoded. A budget entirely
    // above the finite range need not have a finite upper neighbor.
    let mut hi = 0x7f800000u32;
    while lo + 1 < hi
        invariant
            lo < hi <= 0x7f800000,
            Storage::F32.decode(lo as int) < real_dy(lower),
            hi < 0x7f800000 ==> Storage::F32.decode(hi as int) > real_dy(upper),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        let value = match decode_f32(mid) {
            Some(d) => d,
            None => return false,
        };
        if exact::cmp(value, lower) < 0 {
            lo = mid;
        } else if exact::cmp(value, upper) > 0 {
            hi = mid;
        } else {
            return false;
        }
    }
    proof {
        assert forall|b: int| #[trigger] Storage::F32.finite(b) implies abs(
            Storage::F32.decode(b) - real_dy(x),
        ) > real_dy(tol) by {
            lemma_outside(b, lo as int, hi as int, real_dy(x), real_dy(tol));
        }
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn dy(m: i128, e: i64) -> CoreDy {
        CoreDy { m, e }
    }

    #[test]
    fn midpoint_and_closed_endpoints() {
        for sign in [-1, 1] {
            let midpoint = dy(sign * ((1 << 24) + 1), -24);
            assert!(excludes(midpoint, dy(1, -25)));
            assert!(!excludes(midpoint, dy(1, -24)));
            // Only the lower or only the upper neighbor touches the budget.
            for offset in [1, 3] {
                let x = dy(sign * ((1 << 25) + offset), -25);
                assert!(excludes(x, dy(1, -26)));
                assert!(!excludes(x, dy(1, -25)));
            }
            assert!(!excludes(dy(sign, 0), dy(0, 0)));
        }
    }

    #[test]
    fn zeros_subnormals_and_first_normal() {
        for bits in [0, 0x80000000, 1, 0x80000001, 0x00800000] {
            assert!(!excludes(decode_f32(bits).unwrap(), dy(0, 0)));
        }
        for m in [1, -1, 3, -3, (1 << 24) - 1] {
            assert!(excludes(dy(m, -150), dy(1, -151)));
            assert!(!excludes(dy(m, -150), dy(1, -150)));
        }
    }

    #[test]
    fn beyond_last_finite_and_arithmetic_limits() {
        for sign in [-1, 1] {
            assert!(excludes(dy(sign, 128), dy(1, 103)));
            assert!(!excludes(dy(sign, 128), dy(1, 104)));
        }
        assert!(!excludes(dy(1, 128), dy(-1, 0)));
        assert!(!excludes(dy(i128::MIN, i64::MAX), dy(0, 0)));
    }
}
