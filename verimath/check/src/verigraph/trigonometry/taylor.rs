//! Formal derivatives of the two finite partial sums from the native model.
use super::polynomial::*;
use crate::model_proofs::opspec::exponential::*;
use crate::model_proofs::opspec::value as values;
use verimath_model::opspec::value::exponential::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn terms(x: real, odd: nat) -> spec_fn(nat) -> real {
    |k: nat| pow(-1real, k) * pow(x, 2 * k + odd) / factorial(2 * k + odd)
}

pub(super) open spec fn cosine(x: real, n: nat) -> real {
    partial(terms(x, 0), n)
}

pub(super) open spec fn sine(x: real, n: nat) -> real {
    partial(terms(x, 1), n)
}

pub(super) open spec fn cos_poly(n: nat) -> Polynomial {
    Polynomial {
        f: |x: real| cosine(x, n),
        d: |x: real|
            if n == 0 {
                0real
            } else {
                -sine(x, (n - 1) as nat)
            },
    }
}

pub(super) open spec fn sin_poly(n: nat) -> Polynomial {
    Polynomial { f: |x: real| sine(x, n), d: |x: real| cosine(x, n) }
}

spec fn monomial(n: nat) -> Polynomial {
    Polynomial {
        f: |x: real| term(x, n),
        d: |x: real|
            if n == 0 {
                0real
            } else {
                term(x, (n - 1) as nat)
            },
    }
}

proof fn divide(a: real, b: real, c: real)
    requires
        c > 0real,
        a * c == b,
    ensures
        a == b * (1real / c),
{
    assert(a == b * (1real / c)) by (nonlinear_arith)
        requires
            c > 0real,
            a * c == b,
    ;
}

proof fn monomial_step(n: nat, x: real)
    requires
        n > 0,
    ensures
        ({
            let p = monomial((n - 1) as nat).mul(Polynomial::identity()).mul(
                Polynomial::constant(1real / (n as real)),
            );
            &&& (p.f)(x) == (monomial(n).f)(x)
            &&& (p.d)(x) == (monomial(n).d)(x)
        }),
{
    let k = (n - 1) as nat;
    let d = n as real;
    poly_step(x, n);
    poly_step(x, k);
    assert(term(x, n) * d == term(x, k) * x) by (nonlinear_arith)
        requires
            d * term(x, n) == x * term(x, k),
    ;
    divide(term(x, n), term(x, k) * x, d);
    let v = (monomial(k).d)(x);
    assert(x * v == (k as real) * term(x, k)) by {
        if k == 0 {
            assert(x * 0real == 0real && 0real * term(x, k) == 0real) by (nonlinear_arith);
        }
    }
    assert(term(x, k) * d == v * x + term(x, k) * 1real) by (nonlinear_arith)
        requires
            x * v == (k as real) * term(x, k),
            d == k as real + 1real,
    ;
    divide(term(x, k), v * x + term(x, k) * 1real, d);
    assert((term(x, k) * x) * 0real == 0real) by (nonlinear_arith);
}

proof fn factorial_term(n: nat, b: real)
    requires
        b >= 1real,
    ensures
        monomial(n).regular(b),
    decreases n,
{
    if n == 0 {
        Polynomial::basic(1real, b);
        let one = Polynomial::constant(1real);
        assert forall|x: real| #[trigger] (one.f)(x) == (monomial(n).f)(x) by {
            poly_step(x, n);
        }
        one.same(monomial(n), b);
    } else {
        let k = (n - 1) as nat;
        factorial_term(k, b);
        let a = Polynomial::constant(1real / (n as real));
        let t = Polynomial::identity();
        Polynomial::basic(1real / (n as real), b);
        monomial(k).product(t, b);
        monomial(k).mul(t).product(a, b);
        let p = monomial(k).mul(t).mul(a);
        assert forall|x: real| #[trigger] (p.f)(x) == (monomial(n).f)(x) by {
            monomial_step(n, x);
        }
        assert forall|x: real| #[trigger] (p.d)(x) == (monomial(n).d)(x) by {
            monomial_step(n, x);
        }
        p.same(monomial(n), b);
    }
}

pub(super) proof fn signed_term(x: real, k: nat, odd: nat)
    ensures
        terms(x, odd)(k) == pow(-1real, k) * term(x, 2 * k + odd),
        partial(terms(x, odd), k + 1) == partial(terms(x, odd), k) + terms(x, odd)(k),
{
    let a = pow(-1real, k);
    let y = pow(x, 2 * k + odd);
    let d = factorial(2 * k + odd);
    values::series_denominators_positive(2 * k + odd);
    assert(a * y / d == a * (y / d)) by (nonlinear_arith)
        requires
            d > 0real,
    ;
}

pub(super) open spec fn component(n: nat, odd: nat) -> Polynomial {
    if odd == 0 {
        cos_poly(n)
    } else {
        sin_poly(n)
    }
}

spec fn increment(n: nat, odd: nat) -> Polynomial {
    Polynomial::constant(pow(-1real, n)).mul(monomial(2 * n + odd))
}

proof fn next(x: real, n: nat, odd: nat)
    requires
        odd <= 1,
    ensures
        ({
            let p = component(n, odd).add(increment(n, odd));
            &&& (p.f)(x) == (component(n + 1, odd).f)(x)
            &&& (p.d)(x) == (component(n + 1, odd).d)(x)
        }),
{
    let sign = pow(-1real, n);
    signed_term(x, n, 0);
    signed_term(x, n, 1);
    assert(0real * term(x, 2 * n + odd) == 0real) by (nonlinear_arith);
    if odd == 0 {
        if n == 0 {
            assert(sign * 0real == 0real) by (nonlinear_arith);
        } else {
            let k = (n - 1) as nat;
            signed_term(x, k, 1);
            let y = term(x, 2 * k + 1);
            assert(sign * y == -(pow(-1real, k) * y)) by (nonlinear_arith)
                requires
                    sign == -1real * pow(-1real, k),
            ;
        }
    }
}

pub(super) proof fn partial_sum(n: nat, b: real, odd: nat)
    requires
        b >= 1real,
        odd <= 1,
    ensures
        component(n, odd).regular(b),
    decreases n,
{
    if n == 0 {
        Polynomial::basic(0real, b);
        Polynomial::constant(0real).same(component(n, odd), b);
    } else {
        let k = (n - 1) as nat;
        partial_sum(k, b, odd);
        let c = pow(-1real, k);
        factorial_term(2 * k + odd, b);
        Polynomial::basic(c, b);
        Polynomial::constant(c).product(monomial(2 * k + odd), b);
        component(k, odd).sum(increment(k, odd), b);
        let p = component(k, odd).add(increment(k, odd));
        assert forall|x: real| #[trigger] (p.f)(x) == (component(n, odd).f)(x) by {
            next(x, k, odd);
        }
        assert forall|x: real| #[trigger] (p.d)(x) == (component(n, odd).d)(x) by {
            next(x, k, odd);
        }
        p.same(component(n, odd), b);
    }
}

pub(super) proof fn origin(n: nat)
    ensures
        sine(0real, n) == 0real,
        cosine(0real, n) == if n == 0 {
            0real
        } else {
            1real
        },
    decreases n,
{
    if n > 0 {
        let k = (n - 1) as nat;
        origin(k);
        signed_term(0real, k, 0);
        signed_term(0real, k, 1);
        values::series_denominators_positive(2 * k + 1);
        values::series_denominators_positive(2 * k);
        assert(pow(0real, 2 * k + 1) == 0real);
        if k > 0 {
            assert(pow(0real, 2 * k) == 0real);
            assert(0real / factorial(2 * k) == 0real) by (nonlinear_arith)
                requires
                    factorial(2 * k) > 0real,
            ;
            assert(term(0real, 2 * k) == 0real);
            assert(pow(-1real, k) * term(0real, 2 * k) == 0real) by (nonlinear_arith)
                requires
                    term(0real, 2 * k) == 0real,
            ;
        } else {
            poly_step(0real, 0);
            assert(pow(-1real, 0) == 1real);
        }
    }
}

} // verus!
