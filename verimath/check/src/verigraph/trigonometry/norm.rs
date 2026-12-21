//! The derivative of C_n² + S_n² reduces to the last sine term times 2 C_n.
//! As that term vanishes uniformly, the norm stays arbitrarily close to one.
use super::majorant::*;
use super::mean::*;
use super::polynomial::*;
use super::taylor::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

spec fn norm(n: nat) -> Polynomial {
    let c = cos_poly(n);
    let s = sin_poly(n);
    c.mul(c).add(s.mul(s))
}

proof fn norm_polynomial(n: nat, b: real)
    requires
        b >= 1real,
    ensures
        norm(n).regular(b),
{
    let c = cos_poly(n);
    let s = sin_poly(n);
    partial_sum(n, b, 0);
    partial_sum(n, b, 1);
    c.product(c, b);
    s.product(s, b);
    c.mul(c).sum(s.mul(s), b);
}

proof fn derivative(x: real, n: nat, cap: real, delta: real)
    requires
        n >= 1,
        abs(cosine(x, n)) <= cap,
        abs(sine(x, n) - sine(x, (n - 1) as nat)) <= delta,
    ensures
        abs((norm(n).d)(x)) <= 2real * (cap * delta),
{
    let c = cosine(x, n);
    let s = sine(x, n);
    let t = sine(x, (n - 1) as nat);
    times(c, s - t, cap, delta);
    assert(-t * c + c * (-t) == -2real * (c * t)) by (nonlinear_arith);
    assert(c * s + s * c == 2real * (c * s)) by (nonlinear_arith);
    assert(c * (s - t) == c * s - c * t) by (nonlinear_arith);
}

proof fn norm_bound(b: real, eps: real) -> (start: nat)
    requires
        b >= 1real,
        eps > 0real,
    ensures
        start >= 1,
        forall|n: nat, x: real|
            #![trigger cosine(x, n)]
            #![trigger sine(x, n)]
            n >= start && abs(x) <= b ==> {
                &&& abs(cosine(x, n)) <= 1real + eps
                &&& abs(sine(x, n)) <= 1real + eps
            },
{
    let cap = cosine_cap(b);
    let delta = eps / (2real * cap * b);
    let slope = 2real * (cap * delta);
    assert(delta > 0real && slope >= 0real && slope * b == eps) by (nonlinear_arith)
        requires
            delta == eps / (2real * cap * b),
            slope == 2real * (cap * delta),
            cap >= 1real,
            b >= 1real,
            eps > 0real,
    ;
    let start = sine_tail(b, delta);
    assert forall|n: nat, x: real|
        #![trigger cosine(x, n)]
        #![trigger sine(x, n)]
        n >= start && abs(x) <= b implies {
        &&& abs(cosine(x, n)) <= 1real + eps
        &&& abs(sine(x, n)) <= 1real + eps
    } by {
        let p = norm(n);
        norm_polynomial(n, b);
        assert forall|u: real| abs(u) <= b implies abs(#[trigger] (p.d)(u)) <= slope by {
            derivative(u, n, cap, delta);
        }
        mean(p, b, 0real, x, slope);
        origin(n);
        assert(n >= 1);
        assert(cosine(0real, n) == 1real && sine(0real, n) == 0real);
        assert((p.f)(0real) == cosine(0real, n) * cosine(0real, n) + sine(0real, n) * sine(
            0real,
            n,
        ));
        assert((p.f)(0real) == 1real) by (nonlinear_arith)
            requires
                (p.f)(0real) == cosine(0real, n) * cosine(0real, n) + sine(0real, n) * sine(
                    0real,
                    n,
                ),
                cosine(0real, n) == 1real,
                sine(0real, n) == 0real,
        ;
        assert(slope * abs(x - 0real) <= eps) by (nonlinear_arith)
            requires
                abs(x - 0real) <= b,
                slope >= 0real,
                slope * b == eps,
        ;
        let c = cosine(x, n);
        let s = sine(x, n);
        assert(c * c + s * s <= 1real + eps);
        assert(-(1real + eps) <= c <= 1real + eps && -(1real + eps) <= s <= 1real + eps)
            by (nonlinear_arith)
            requires
                c * c + s * s <= 1real + eps,
                eps > 0real,
        ;
    }
    start
}

pub(super) proof fn approximation(b: real, eps: real, odd: nat) -> (cutoff: nat)
    requires
        b >= 1real,
        eps > 0real,
        odd <= 1,
    ensures
        forall|x: real, n: nat|
            abs(x) <= b && n >= cutoff ==> abs(#[trigger] partial(terms(x, odd), n)) <= 1real + eps,
        forall|x: real, y: real, n: nat|
            abs(x) <= b && abs(y) <= b && n >= cutoff ==> abs(
                #[trigger] partial(terms(x, odd), n) - #[trigger] partial(terms(y, odd), n),
            ) <= (1real + eps) * abs(x - y),
{
    let start = norm_bound(b, eps);
    assert forall|x: real, n: nat| abs(x) <= b && n >= start + 1 implies abs(
        #[trigger] partial(terms(x, odd), n),
    ) <= 1real + eps by {
        assert(abs(cosine(x, n)) <= 1real + eps && abs(sine(x, n)) <= 1real + eps);
    }
    assert forall|x: real, y: real, n: nat|
        abs(x) <= b && abs(y) <= b && n >= start + 1 implies abs(
        #[trigger] partial(terms(x, odd), n) - #[trigger] partial(terms(y, odd), n),
    ) <= (1real + eps) * abs(x - y) by {
        let p = component(n, odd);
        partial_sum(n, b, odd);
        assert forall|t: real| abs(t) <= b implies abs(#[trigger] (p.d)(t)) <= 1real + eps by {
            assert(abs(cosine(t, n)) <= 1real + eps && abs(sine(t, n)) <= 1real + eps);
            let k = (n - 1) as nat;
            assert(abs(cosine(t, k)) <= 1real + eps && abs(sine(t, k)) <= 1real + eps);
        }
        mean(p, b, y, x, 1real + eps);
    }
    start + 1
}

} // verus!
