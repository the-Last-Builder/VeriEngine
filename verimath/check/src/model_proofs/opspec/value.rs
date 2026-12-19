//! Proof laws for powers of two, dyadic scaling, and native transcendental uniqueness.
use crate::model_proofs::number as number_proofs;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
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

/// Shift a signed binary exponent by a natural number of places.
pub proof fn lemma_two_shift(k: int, n: nat)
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

/// Interpret a finite dyadic by its signed significand and exact binary scale.
pub proof fn lemma_dy_scale(d: CoreDy)
    ensures
        real_dy(d) == d.m as real * two(d.e as int),
{
    number_proofs::lemma_dy_to_rat_def(d);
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

/// The Taylor and Leibniz coefficients never divide by zero, including at index zero.
pub proof fn series_denominators_positive(n: nat)
    ensures
        factorial(n) > 0real,
        (2 * n + 1) as real > 0real,
        factorial(n) * (2 * n + 1) as real > 0real,
    decreases n,
{
    if n > 0 {
        series_denominators_positive((n - 1) as nat);
        assert(n as real * factorial((n - 1) as nat) > 0real) by (nonlinear_arith)
            requires
                n as real > 0real,
                factorial((n - 1) as nat) > 0real,
        ;
    }
    assert(factorial(n) * (2 * n + 1) as real > 0real) by (nonlinear_arith)
        requires
            factorial(n) > 0real,
            (2 * n + 1) as real > 0real,
    ;
}

/// Two distinct limits would give disjoint open intervals containing a common partial sum.
pub proof fn series_is_limit(f: spec_fn(nat) -> real, s: real)
    ensures
        (series(f) == Some(s)) == limit(f, s),
{
    if exists|t: real| limit(f, t) {
        let t = choose|t: real| limit(f, t);
        if limit(f, s) && s != t {
            let eps = abs(s - t) / 2real;
            assert(converges(f, s, eps));
            assert(converges(f, t, eps));
            let i = choose|i: nat| within(f, s, eps, i);
            let j = choose|j: nat| within(f, t, eps, j);
            // The two cutoffs may differ. Their sum is at least both, so
            // the same approximation would lie strictly within half the
            // separation of each candidate. The strict inequalities matter.
            assert(abs(partial(f, i + j) - s) < eps);
            assert(abs(partial(f, i + j) - t) < eps);
            assert(false);
        }
    }
}

pub proof fn log_is_unique_inverse(x: real, y: real)
    ensures
        (log(x) == Some(y)) == (x > 0real && exp(y) == Some(x) && forall|z: real|
            exp(z) == Some(x) ==> z == y),
{
    if x > 0real && (exists|z: real| exp(z) == Some(x)) {
        let z = choose|z: real| exp(z) == Some(x);
        assert(exp(z) == Some(x));
    }
}

// Equal squares alone would also admit opposite signs. Nonnegativity of
// both witnesses removes that ambiguity. The equivalence identifies any
// returned root; it does not supply a root for every nonnegative input.
pub proof fn sqrt_is_principal_root(x: real, y: real)
    ensures
        (sqrt(x) == Some(y)) == (y >= 0real && y * y == x),
{
    assert(y * y >= 0real) by (nonlinear_arith);
    assert(principal_root(x, y) == (y >= 0real && y * y == x));
    if exists|z: real| principal_root(x, z) {
        let z = choose|z: real| principal_root(x, z);
        if principal_root(x, y) {
            assert(z == y) by (nonlinear_arith)
                requires
                    z >= 0real,
                    y >= 0real,
                    z * z == y * y,
            ;
        }
    }
}

proof fn constant_partial_sum(f: spec_fn(nat) -> real, n: nat)
    requires
        n > 0,
        forall|i: nat| i > 0 ==> #[trigger] f(i) == 0real,
    ensures
        partial(f, n) == f(0),
    decreases n,
{
    if n > 1 {
        constant_partial_sum(f, (n - 1) as nat);
    } else {
        assert(partial(f, 0) == 0real);
    }
}

// A concrete existence proof: when all terms after the first vanish,
// cutoff 1 works for every positive epsilon. `series_at_zero` proves that
// premise for the exponential and both trigonometric series at zero.
proof fn series_with_zero_tail(f: spec_fn(nat) -> real)
    requires
        forall|i: nat| i > 0 ==> #[trigger] f(i) == 0real,
    ensures
        series(f) == Some(f(0)),
{
    assert forall|eps: real| eps > 0real implies #[trigger] converges(f, f(0), eps) by {
        assert forall|n: nat| n >= 1 implies abs(#[trigger] partial(f, n) - f(0)) < eps by {
            constant_partial_sum(f, n);
        }
        assert(within(f, f(0), eps, 1));
    }
    series_is_limit(f, f(0));
}

pub proof fn series_at_zero()
    ensures
        exp(0real) == Some(1real),
        trig(0real, 0) == Some(1real),
        trig(0real, 1) == Some(0real),
{
    let e = |n: nat| pow(0real, n) / factorial(n);
    assert forall|n: nat| n > 0 implies #[trigger] e(n) == 0real by {
        series_denominators_positive(n);
        assert(pow(0real, n) == 0real);
    }
    series_with_zero_tail(e);
    assert forall|odd: nat| odd <= 1 implies #[trigger] trig(0real, odd) == Some(
        if odd == 0 {
            1real
        } else {
            0real
        },
    ) by {
        let f = |n: nat| pow(-1real, n) * pow(0real, 2 * n + odd) / factorial(2 * n + odd);
        assert forall|n: nat| n > 0 || odd > 0 implies #[trigger] f(n) == 0real by {
            series_denominators_positive(2 * n + odd);
            assert(pow(0real, 2 * n + odd) == 0real);
            assert(pow(-1real, n) * pow(0real, 2 * n + odd) == 0real) by (nonlinear_arith)
                requires
                    pow(0real, 2 * n + odd) == 0real,
            ;
        }
        series_with_zero_tail(f);
        if odd == 0 {
            assert(f(0) == 1real);
        } else {
            assert(f(0) == 0real);
        }
    }
}

// Conversely, consecutive sums of ones differ by exactly one. They cannot
// both lie strictly within 1/2 of any proposed limit, however late the cutoff.
proof fn divergent_series_has_no_value()
    ensures
        series(|n: nat| 1real) == None::<real>,
{
    let f = |n: nat| 1real;
    if exists|s: real| limit(f, s) {
        let s = choose|s: real| limit(f, s);
        assert(converges(f, s, 0.5real));
        let n = choose|n: nat| within(f, s, 0.5real, n);
        assert(abs(partial(f, n) - s) < 0.5real);
        assert(abs(partial(f, n + 1) - s) < 0.5real);
        assert(partial(f, n + 1) == partial(f, n) + 1real);
    }
}

} // verus!
