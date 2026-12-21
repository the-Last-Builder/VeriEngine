//! The nonnegative exponential series controls each signed term and
//! supplies a uniform tail bound without requiring a native exponential.
use super::polynomial::*;
use super::taylor::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::series::*;
use crate::model_proofs::opspec::exponential::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::exponential::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

proof fn term_size(x: real, b: real, n: nat)
    requires
        abs(x) <= b,
    ensures
        abs(term(x, n)) <= term(b, n),
    decreases n,
{
    poly_step(x, n);
    poly_step(b, n);
    if n > 0 {
        let k = (n - 1) as nat;
        term_size(x, b, k);
        times(x, term(x, k), b, term(b, k));
        let t = n as real;
        assert(-term(b, n) <= term(x, n) <= term(b, n)) by (nonlinear_arith)
            requires
                t > 0real,
                t * term(x, n) == x * term(x, k),
                t * term(b, n) == b * term(b, k),
                -(b * term(b, k)) <= x * term(x, k) <= b * term(b, k),
        ;
    }
}

proof fn sign(k: nat)
    ensures
        abs(pow(-1real, k)) == 1real,
    decreases k,
{
    if k > 0 {
        let j = (k - 1) as nat;
        sign(j);
        magnitude(-1real, pow(-1real, j));
    }
}

proof fn alternating_size(x: real, b: real, k: nat, odd: nat)
    requires
        abs(x) <= b,
    ensures
        abs(terms(x, odd)(k)) <= term(b, 2 * k + odd),
{
    sign(k);
    signed_term(x, k, odd);
    term_size(x, b, 2 * k + odd);
    magnitude(pow(-1real, k), term(x, 2 * k + odd));
}

proof fn cosine_size(x: real, b: real, n: nat)
    requires
        abs(x) <= b,
        n >= 1,
    ensures
        abs(cosine(x, n)) <= poly(b, (2 * n - 1) as nat),
    decreases n,
{
    let k = (n - 1) as nat;
    signed_term(x, k, 0);
    alternating_size(x, b, k, 0);
    poly_step(b, 2 * k);
    if k > 0 {
        cosine_size(x, b, k);
    }
    poly_monotone(b, b, 2 * k, (2 * n - 1) as nat);
}

pub(super) proof fn cosine_cap(b: real) -> (cap: real)
    requires
        b >= 1real,
    ensures
        cap >= 1real,
        forall|x: real, n: nat| abs(x) <= b && n >= 1 ==> abs(#[trigger] cosine(x, n)) <= cap,
{
    let a = Cut::point(b);
    let e = a.exp_nonnegative();
    cuts::lemma_point(b);
    lemma_series(a);
    let cap = choose|c: real| !e.above(c);
    assert forall|x: real, n: nat| abs(x) <= b && n >= 1 implies abs(#[trigger] cosine(x, n))
        <= cap by {
        cosine_size(x, b, n);
        let t = poly(b, (2 * n - 1) as nat);
        lemma_series_lower(a, b, (2 * n - 1) as nat);
        assert(!Cut::point(t).above(cap));
    }
    if cap < 1real {
        assert(Cut::point(1real).above(cap));
    }
    cap
}

pub(super) proof fn sine_tail(b: real, eps: real) -> (start: nat)
    requires
        b >= 1real,
        eps > 0real,
    ensures
        start >= 1,
        forall|x: real, n: nat|
            abs(x) <= b && n >= start ==> abs(#[trigger] sine(x, n) - sine(x, (n - 1) as nat))
                <= eps,
{
    let a = Cut::point(b);
    let e = a.exp_nonnegative();
    let cutoff = lemma_series_limit(b, eps);
    assert forall|x: real, n: nat| abs(x) <= b && n >= cutoff + 1 implies abs(
        #[trigger] sine(x, n) - sine(x, (n - 1) as nat),
    ) <= eps by {
        let k = (n - 1) as nat;
        signed_term(x, k, 1);
        alternating_size(x, b, k, 1);
        poly_step(b, 2 * k + 1);
        assert(e.below(poly(b, 2 * k) + eps));
        assert(!e.below(poly(b, 2 * k + 1)));
        let t = choose|t: real| t < poly(b, 2 * k) + eps && !e.above(t);
        if t < poly(b, 2 * k + 1) {
            assert(e.below(poly(b, 2 * k + 1)));
        }
    }
    cutoff + 1
}

} // verus!
