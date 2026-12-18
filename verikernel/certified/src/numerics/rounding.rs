//! Exact positive F32 midpoint cells and sufficient tests for rounding a whole interval.
use super::dyadic::*;
use super::exponential::exp_reciprocal_bound;
use verikernel_hardware_numerics::scalar::rounding::interval::*;
use verikernel_hardware_numerics::scalar::rounding::*;
use verikernel_spec_model::analysis::{logarithm, multiplication, positive, root, Cut};
use verikernel_spec_model::number::*;
use verikernel_spec_model::opspec::semantics::*;
use verikernel_spec_model::opspec::value::*;
use verikernel_spec_model::opspec::Storage;
use verikernel_spec_model::CoreValueRange;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

proof fn lemma_pow2_product(a: nat, b: nat)
    ensures
        pow2(a + b) as real == pow2(a) as real * pow2(b) as real,
{
    lemma_pow2_adds(a, b);
    assert((pow2(a) * pow2(b)) as real == pow2(a) as real * pow2(b) as real) by (nonlinear_arith);
}

// Move the binary point across the fraction field, or by one bit for a midpoint.
proof fn lemma_shift(k: int, n: nat)
    ensures
        two(k) > 0real,
        two(k + n) == pow2(n) as real * two(k),
{
    lemma_pow2_pos(n);
    if k >= 0 {
        lemma_pow2_pos(k as nat);
        lemma_pow2_product(n, k as nat);
    } else {
        lemma_pow2_pos((-k) as nat);
        let a = pow2((-k) as nat) as real;
        let b = pow2(n) as real;
        if k + n >= 0 {
            lemma_pow2_product((-k) as nat, (k + n) as nat);
            let c = pow2((k + n) as nat) as real;
            assert(1real / a > 0real && c == b * (1real / a)) by (nonlinear_arith)
                requires
                    a > 0real,
                    b == a * c,
            ;
        } else {
            lemma_pow2_product(n, (-(k + n)) as nat);
            let c = pow2((-(k + n)) as nat) as real;
            assert(1real / a > 0real && 1real / c == b * (1real / a)) by (nonlinear_arith)
                requires
                    a > 0real,
                    a == b * c,
            ;
        }
    }
}

proof fn lemma_decode(b: int)
    requires
        0 <= b <= 0x7f7fffff,
    ensures
        Storage::F32.sign_bit() == 0x80000000,
        Storage::F32.finite(b),
        ({
            let e = b / 8388608;
            let s = b % 8388608 + if e == 0 {
                0int
            } else {
                8388608
            };
            let k = if e == 0 {
                -149
            } else {
                e - 150
            };
            Storage::F32.decode(b) == s as real * two(k)
        }),
{
    let t = Storage::F32;
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.sign_bit() == 0x80000000 && pow2(Storage::F32.bits()) == 0x100000000
        && pow2(Storage::F32.fraction_bits()) == 8388608) by (compute);
    assert(b % t.sign_bit() == b);
    let e = b / 8388608;
    let f = (b % 8388608) as real;
    let k = if e == 0 {
        -149
    } else {
        e - 150
    };
    lemma_shift(k, 23);
    assert(two(k + 23) == 8388608real * two(k));
    let a = if e == 0 {
        f / 8388608real
    } else {
        1real + f / 8388608real
    };
    assert(t.decode(b) == a * two(k + 23));
    let s = b % 8388608 + if e == 0 {
        0int
    } else {
        8388608
    };
    assert(a * two(k + 23) == s as real * two(k)) by (nonlinear_arith)
        requires
            8388608real * a == s as real,
            two(k + 23) == 8388608real * two(k),
    ;
}

proof fn lemma_dy_scale(d: CoreDy)
    ensures
        real_dy(d) == d.m as real * two(d.e as int),
{
    lemma_dy_to_rat_def(d);
    if d.e < 0 {
        let p = pow2((-d.e) as nat) as real;
        assert(d.m as real / p == d.m as real * (1real / p)) by (nonlinear_arith)
            requires
                p > 0real,
        ;
    } else {
        let p = pow2(d.e as nat);
        assert((d.m * p) as real / 1real == d.m as real * p as real) by (nonlinear_arith);
    }
}

// Use the spacing of the *lower* word. On a carry the successor has a new
// leading one, worth twice as many old steps except at the first normal.
fn midpoint(b: u32) -> (d: CoreDy)
    requires
        b < 0x7f7fffff,
    ensures
        Storage::F32.sign_bit() == 0x80000000,
        Storage::F32.finite(b as int),
        Storage::F32.finite(b + 1),
        0real < real_dy(d),
        Storage::F32.decode(b as int) < real_dy(d) < Storage::F32.decode(b + 1),
        2real * real_dy(d) == Storage::F32.decode(b as int) + Storage::F32.decode(b + 1),
{
    let unit = 0x00800000u32;
    let e = b / unit;
    let f = b % unit;
    let s = if e == 0 {
        f
    } else {
        unit + f
    };
    // One half-step is 2^(e - bias - 23 - 1); field zero uses exponent one.
    let d = CoreDy {
        m: (2 * s + 1) as i128,
        e: if e == 0 {
            -150
        } else {
            e as i64 - 151
        },
    };
    proof {
        let k = d.e + 1;
        let t = Storage::F32;
        lemma_decode(b as int);
        lemma_decode(b + 1);
        lemma_dy_scale(d);
        lemma_shift(d.e as int, 1);
        lemma2_to64();
        assert(t.decode(b as int) == s as real * two(k));
        if f == 8388607 {
            assert((b + 1) % 8388608 == 0 && (b + 1) / 8388608 == e + 1);
            if e != 0 {
                lemma_shift(k, 1);
                assert(t.decode(b + 1) == 8388608real * two(k + 1));
                assert(two(k + 1) == 2real * two(k));
                assert((s + 1) as real == 16777216real);
            } else {
                assert(t.decode(b + 1) == 8388608real * two(k));
                assert((s + 1) as real == 8388608real);
            }
        } else {
            assert((b + 1) % 8388608 == f + 1 && (b + 1) / 8388608 == e);
        }
        assert(t.decode(b + 1) == (s + 1) as real * two(k));
        let step = two(d.e as int);
        assert(0real < real_dy(d) && t.decode(b as int) < real_dy(d) < t.decode(b + 1) && 2real
            * real_dy(d) == t.decode(b as int) + t.decode(b + 1)) by (nonlinear_arith)
            requires
                step > 0real,
                s >= 0,
                real_dy(d) == (2 * s + 1) as real * step,
                t.decode(b as int) == s as real * two(k),
                t.decode(b + 1) == (s + 1) as real * two(k),
                two(k) == 2real * step,
        ;
    }
    d
}

/// Exact open nearest-rounding cell. Both adjacent words must be finite;
/// the predecessor of the smallest positive subnormal is +0.
pub fn f32_cell(word: u32) -> (cell: Option<CoreValueRange>)
    ensures
        cell.is_some() == (0 < word < 0x7f7fffff),
        match cell {
            Some(r) => strict_cell(word as int, real_dy(r.lo), real_dy(r.hi)),
            None => true,
        },
{
    if word == 0 || word >= 0x7f7fffff {
        return None;
    }
    Some(CoreValueRange { lo: midpoint(word - 1), hi: midpoint(word) })
}

proof fn lemma_mul_bound(a: CoreDy, b: CoreDy, c: CoreDy)
    ensures
        rat_le(rat_mul(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(c)) == (real_dy(a) * real_dy(b)
            <= real_dy(c)),
        rat_le(dy_to_rat(c), rat_mul(dy_to_rat(a), dy_to_rat(b))) == (real_dy(c) <= real_dy(a)
            * real_dy(b)),
{
    lemma_dy_to_rat_wf(a);
    lemma_dy_to_rat_wf(b);
    lemma_dy_to_rat_wf(c);
    lemma_rat_mul(dy_to_rat(a), dy_to_rat(b));
    lemma_rat_compare(rat_mul(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(c));
    lemma_rat_compare(dy_to_rat(c), rat_mul(dy_to_rat(a), dy_to_rat(b)));
}

proof fn lemma_inverse_bounds(x: Cut, lo: real, hi: real, a: real, b: real)
    requires
        x.wf(),
        !x.below(lo),
        !x.above(hi),
        0real < lo <= hi,
        0real < a < b,
        1real / (b * b) < lo,
        hi < 1real / (a * a),
    ensures
        x.above(0real),
        x.sqrt().reciprocal().wf(),
        x.sqrt().reciprocal().above(0real),
        x.sqrt().reciprocal().above(a),
        x.sqrt().reciprocal().below(b),
{
    assert(x.above(0real));
    assert(x.above(1real / (b * b)));
    assert(x.below(1real / (a * a)));
    root::lemma_inverse_root_order(x, a);
    root::lemma_inverse_root_order(x, b);
    multiplication::lemma_inverse_sqrt(x);
    root::lemma_sqrt(x);
    assert(0real * 0real == 0real);
    positive::lemma_reciprocal(x.sqrt());
}

/// Certify one positive F32 result for 1/sqrt(x) on the entire closed input.
/// False is inconclusive, including ties, unsupported words and arithmetic gaps.
pub fn inverse_sqrt_rounds_to(input: CoreValueRange, word: u32) -> (ok: bool)
    ensures
        ok ==> range_well_formed(input) && 0real < real_dy(input.lo),
        ok ==> forall|x: Cut|
            x.wf() && !x.below(real_dy(input.lo)) && !#[trigger] x.above(real_dy(input.hi)) ==> {
                let y = x.sqrt().reciprocal();
                &&& x.above(0real)
                &&& y.wf()
                &&& y.above(0real)
                &&& completed::nearest_defined(y)
                &&& completed::castable(y)
                &&& completed::nearest(y) == word as int
            },
{
    if input.lo.m <= 0 || !dy_le(input.lo, input.hi) {
        return false;
    }
    let cell = match f32_cell(word) {
        Some(c) => c,
        None => return false,
    };
    // Inverse root reverses order. Prove hi * a^2 < 1 < lo * b^2 for
    // midpoint cell (a,b), rounding each product toward the unsafe side.
    let one = core_dy_one();
    let aa = match dy_mul_up(cell.lo, cell.lo) {
        Some(v) => v,
        None => return false,
    };
    let upper = match dy_mul_up(input.hi, aa) {
        Some(v) => v,
        None => return false,
    };
    if !dy_lt(upper, one) {
        return false;
    }
    let bb = match dy_mul_down(cell.hi, cell.hi) {
        Some(v) => v,
        None => return false,
    };
    let lower = match dy_mul_down(input.lo, bb) {
        Some(v) => v,
        None => return false,
    };
    if !dy_lt(one, lower) {
        return false;
    }
    proof {
        lemma_dy_nonneg_iff(input.lo);
        lemma_dy_to_rat_wf(input.hi);
        lemma_rat_compare(rat_zero(), dy_to_rat(input.lo));
        lemma_rat_compare(dy_to_rat(input.lo), dy_to_rat(input.hi));
        lemma_mul_bound(cell.lo, cell.lo, aa);
        lemma_mul_bound(cell.hi, cell.hi, bb);
        lemma_mul_bound(input.hi, aa, upper);
        lemma_mul_bound(input.lo, bb, lower);
        lemma_rat_compare(dy_to_rat(upper), dy_to_rat(one));
        lemma_rat_compare(dy_to_rat(one), dy_to_rat(lower));
        assert(0real / 1real == 0real && 1real / 1real == 1real) by (nonlinear_arith);
        let lo = real_dy(input.lo);
        let hi = real_dy(input.hi);
        let a = real_dy(cell.lo);
        let b = real_dy(cell.hi);
        assert(hi < 1real / (a * a)) by (nonlinear_arith)
            requires
                hi > 0real,
                a > 0real,
                a * a <= real_dy(aa),
                hi * real_dy(aa) < 1real,
        ;
        assert(1real / (b * b) < lo) by (nonlinear_arith)
            requires
                lo > 0real,
                b > 0real,
                real_dy(bb) <= b * b,
                lo * real_dy(bb) > 1real,
        ;
        assert forall|x: Cut| x.wf() && !x.below(lo) && !#[trigger] x.above(hi) implies {
            let y = x.sqrt().reciprocal();
            &&& x.above(0real)
            &&& y.wf()
            &&& y.above(0real)
            &&& completed::nearest_defined(y)
            &&& completed::castable(y)
            &&& completed::nearest(y) == word as int
        } by {
            lemma_inverse_bounds(x, lo, hi, a, b);
            completed::lemma_completed_cell(word as int, a, b, x.sqrt().reciprocal());
        }
    }
    true
}

/// Certify the same positive F32 word for 1/ln(x) on the whole input.
/// The degree is the caller's finite work choice. False is inconclusive.
pub fn inverse_log_rounds_to(input: CoreValueRange, word: u32, degree: u32) -> (ok: bool)
    ensures
        ok ==> range_well_formed(input) && 1real < real_dy(input.lo),
        ok ==> forall|x: Cut|
            x.wf() && !x.below(real_dy(input.lo)) && !#[trigger] x.above(real_dy(input.hi)) ==> {
                let y = x.log().reciprocal();
                &&& x.above(1real)
                &&& x.log().wf()
                &&& x.log().above(0real)
                &&& y.wf()
                &&& y.above(0real)
                &&& completed::nearest_defined(y)
                &&& completed::castable(y)
                &&& completed::nearest(y) == word as int
            },
{
    let one = core_dy_one();
    if !dy_lt(one, input.lo) || !dy_le(input.lo, input.hi) {
        return false;
    }
    let cell = match f32_cell(word) {
        Some(c) => c,
        None => return false,
    };
    // exp(1/b) < lo <= x <= hi < exp(1/a) puts 1/ln(x) strictly inside
    // (a,b). Evaluate only the two sides facing the input interval.
    let left = match exp_reciprocal_bound(cell.hi, degree, true) {
        Some(y) => y,
        None => return false,
    };
    if !dy_lt(left, input.lo) {
        return false;
    }
    let right = match exp_reciprocal_bound(cell.lo, degree, false) {
        Some(y) => y,
        None => return false,
    };
    if !dy_lt(input.hi, right) {
        return false;
    }
    proof {
        lemma_dy_to_rat_wf(input.lo);
        lemma_dy_to_rat_wf(input.hi);
        lemma_dy_to_rat_wf(left);
        lemma_dy_to_rat_wf(right);
        lemma_rat_compare(dy_to_rat(one), dy_to_rat(input.lo));
        lemma_rat_compare(dy_to_rat(input.lo), dy_to_rat(input.hi));
        lemma_rat_compare(dy_to_rat(left), dy_to_rat(input.lo));
        lemma_rat_compare(dy_to_rat(input.hi), dy_to_rat(right));
        let lo = real_dy(input.lo);
        let hi = real_dy(input.hi);
        let a = real_dy(cell.lo);
        let b = real_dy(cell.hi);
        assert(1real / a > 0real && 1real / (1real / a) == a) by (nonlinear_arith)
            requires
                a > 0real,
        ;
        assert(1real / b > 0real && 1real / (1real / b) == b) by (nonlinear_arith)
            requires
                b > 0real,
        ;
        assert(1real / 1real == 1real) by (nonlinear_arith);
        assert(Cut::point(1real / a).exp().above(hi));
        assert forall|x: Cut| x.wf() && !x.below(lo) && !#[trigger] x.above(hi) implies {
            let y = x.log().reciprocal();
            &&& x.above(1real)
            &&& x.log().wf()
            &&& x.log().above(0real)
            &&& y.wf()
            &&& y.above(0real)
            &&& completed::nearest_defined(y)
            &&& completed::castable(y)
            &&& completed::nearest(y) == word as int
        } by {
            assert(x.above(real_dy(left)));
            logarithm::lemma_inverse_log_order(x, 1real / b, 1real / a);
            completed::lemma_completed_cell(word as int, a, b, x.log().reciprocal());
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

    fn point(x: CoreDy) -> CoreValueRange {
        CoreValueRange { lo: x, hi: x }
    }

    #[test]
    fn scale_cells_share_exact_midpoints_with_neighbors() {
        for (word, m, e) in [(0x3db504f3, 23726565, -28), (0x3fb8aa3b, 24204405, -24)] {
            for (code, lower) in [(word - 1, m - 2), (word, m), (word + 1, m + 2)] {
                assert_eq!(
                    f32_cell(code),
                    Some(CoreValueRange {
                        lo: dy(lower, e),
                        hi: dy(lower + 2, e),
                    })
                );
            }
        }
    }

    #[test]
    fn finite_extremes_and_binade_transitions() {
        for (code, lo, hi) in [
            (1, dy(1, -150), dy(3, -150)),
            (0x007fffff, dy(16777213, -150), dy(16777215, -150)),
            (0x00800000, dy(16777215, -150), dy(16777217, -150)),
            (0x3f800000, dy(33554431, -25), dy(16777217, -24)),
            (0x7f7ffffe, dy(33554427, 103), dy(33554429, 103)),
        ] {
            assert_eq!(f32_cell(code), Some(CoreValueRange { lo, hi }));
        }
    }

    #[test]
    fn unsupported_words_do_not_certify() {
        for code in [
            0, 0x80000000, 0x80000001, 0xbf800000, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000,
            0xffffffff,
        ] {
            assert_eq!(f32_cell(code), None);
            assert!(!inverse_sqrt_rounds_to(point(dy(1, 0)), code));
        }
    }

    #[test]
    fn inverse_log_uses_the_requested_precision_and_the_whole_interval() {
        let x = point(dy(2, 0));
        let word = 0x3fb8aa3b;
        assert!(inverse_log_rounds_to(x, word, 9));
        assert!(!inverse_log_rounds_to(x, word - 1, 9));
        assert!(!inverse_log_rounds_to(x, word + 1, 9));
        assert!(!inverse_log_rounds_to(x, word, 3));
        assert!(inverse_log_rounds_to(point(dy(4, 0)), 0x3f38aa3b, 14));
        let around = |r: i128| CoreValueRange {
            lo: dy((2 << 30) - r, -30),
            hi: dy((2 << 30) + r, -30),
        };
        assert!(inverse_log_rounds_to(around(1), word, 9));
        assert!(!inverse_log_rounds_to(around(256), word, 9));
        assert!(!inverse_log_rounds_to(around(-1), word, 9));
        for m in [-1, 0, 1] {
            assert!(!inverse_log_rounds_to(point(dy(m, 0)), word, 9));
        }
        for code in [0, 1, 0x80000000, 0x7f800000] {
            assert!(!inverse_log_rounds_to(x, code, 9));
        }
    }

    #[test]
    fn inverse_root_certifies_only_the_center_code() {
        let x = point(dy(128, 0));
        assert!(inverse_sqrt_rounds_to(x, 0x3db504f3));
        assert!(!inverse_sqrt_rounds_to(x, 0x3db504f2));
        assert!(!inverse_sqrt_rounds_to(x, 0x3db504f4));
        assert!(inverse_sqrt_rounds_to(point(dy(1, 0)), 0x3f800000));
        assert!(inverse_sqrt_rounds_to(point(dy(4, 0)), 0x3f000000));
        assert!(inverse_sqrt_rounds_to(point(dy(1, 298)), 1));
        // Just below 128, with products wider than the dyadic mantissa cap.
        assert!(inverse_sqrt_rounds_to(
            point(dy(i128::MAX, -120)),
            0x3db504f3
        ));
    }

    #[test]
    fn both_closed_endpoints_must_fit() {
        // On the 2^-20 grid around 128 the first and last inputs strictly
        // between the two inverse-square thresholds have offsets -6 and +15.
        let around = |lo: i128, hi: i128| CoreValueRange {
            lo: dy((128 << 20) + lo, -20),
            hi: dy((128 << 20) + hi, -20),
        };
        let word = 0x3db504f3;
        assert!(inverse_sqrt_rounds_to(around(-6, 15), word));
        assert!(!inverse_sqrt_rounds_to(around(-7, 15), word));
        assert!(!inverse_sqrt_rounds_to(around(-6, 16), word));
        assert!(!inverse_sqrt_rounds_to(around(1, -1), word));
    }

    #[test]
    fn nonpositive_inputs_ties_and_exponent_overflow_are_gaps() {
        for lo in [dy(0, 0), dy(-1, 0), dy(i128::MIN, 0)] {
            assert!(!inverse_sqrt_rounds_to(
                CoreValueRange { lo, hi: dy(1, 0) },
                0x3f800000
            ));
        }
        // 1/sqrt(2^300) is the exact midpoint of +0 and the first subnormal.
        assert!(!inverse_sqrt_rounds_to(point(dy(1, 300)), 1));
        assert!(!inverse_sqrt_rounds_to(point(dy(1, i64::MIN)), 0x3db504f3));
        assert!(!inverse_sqrt_rounds_to(
            point(dy(i128::MAX, i64::MAX)),
            0x7f7ffffe
        ));
    }
}
