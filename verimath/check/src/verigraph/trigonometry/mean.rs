//! Sum first-order estimates along a uniform partition. The accumulated
//! quadratic remainder can be made smaller than any proposed excess.
use super::polynomial::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

spec fn node(x: real, h: real, i: nat) -> real {
    x + (i as real) * h
}

proof fn walk(f: spec_fn(real) -> real, x: real, h: real, n: nat, cost: real)
    requires
        forall|i: nat| i < n ==> abs(#[trigger] f(node(x, h, i + 1)) - f(node(x, h, i))) <= cost,
    ensures
        abs(f(node(x, h, n)) - f(x)) <= (n as real) * cost,
    decreases n,
{
    if n > 0 {
        let i = (n - 1) as nat;
        walk(f, x, h, i, cost);
        assert(abs(f(node(x, h, i + 1)) - f(node(x, h, i))) <= cost);
        assert((n as real) * cost == (i as real) * cost + cost) by (nonlinear_arith)
            requires
                n as real == i as real + 1real,
        ;
    } else {
        assert((n as real) * cost == 0real && (n as real) * h == 0real) by (nonlinear_arith)
            requires
                n as real == 0real,
        ;
    }
}

proof fn partition(span: real, m: real, excess: real) -> (n: nat)
    requires
        span > 0real,
        m >= 1real,
        excess > 0real,
    ensures
        ({
            let k = n as real;
            let h = span / k;
            &&& k > 0real && 0real < h <= 1real
            &&& h * k == span && k * h == span
            &&& k * (m * h * h) < excess
        }),
{
    let t = m * span * span / excess + span;
    assert(t > span) by (nonlinear_arith)
        requires
            t == m * span * span / excess + span,
            m >= 1real,
            span > 0real,
            excess > 0real,
    ;
    let n = t.floor() as nat + 1;
    let k = n as real;
    assert(k > t);
    let h = span / k;
    assert(0real < h <= 1real && h * k == span && k * h == span) by (nonlinear_arith)
        requires
            k > span,
            span > 0real,
            h == span / k,
    ;
    assert(k * (m * h * h) < excess) by (nonlinear_arith)
        requires
            k > m * span * span / excess + span,
            k > 0real,
            h * k == span,
            span > 0real,
            excess > 0real,
    ;
    n
}

proof fn ordered(p: Polynomial, b: real, x: real, y: real, s: real)
    requires
        p.regular(b),
        -b <= x <= y <= b,
        s >= 0real,
        forall|t: real| abs(t) <= b ==> abs(#[trigger] (p.d)(t)) <= s,
    ensures
        abs((p.f)(y) - (p.f)(x)) <= s * (y - x),
{
    let m = choose|m: real| #[trigger] p.bound(b, m);
    let f = p.f;
    let excess = abs(f(y) - f(x)) - s * (y - x);
    if x == y {
        assert(s * (y - x) == 0real) by (nonlinear_arith)
            requires
                x == y,
        ;
    } else if excess > 0real {
        let n = partition(y - x, m, excess);
        let h = (y - x) / (n as real);
        let cost = s * h + m * h * h;
        assert forall|i: nat| i < n implies abs(#[trigger] f(node(x, h, i + 1)) - f(node(x, h, i)))
            <= cost by {
            let a = node(x, h, i);
            let c = node(x, h, i + 1);
            assert(x <= a && c == a + h && c <= y) by (nonlinear_arith)
                requires
                    0real <= i as real,
                    i as real + 1real == (i + 1) as real,
                    ((i + 1) as real) <= n as real,
                    h > 0real,
                    (n as real) * h == y - x,
                    a == x + (i as real) * h,
                    c == x + ((i + 1) as real) * h,
            ;
            assert(p.estimate(a, c, m));
            times(h, (p.d)(a), h, s);
            assert(h * s == s * h) by (nonlinear_arith);
        }
        walk(f, x, h, n, cost);
        assert(node(x, h, n) == y);
        assert((n as real) * cost == s * (y - x) + (n as real) * (m * h * h)) by (nonlinear_arith)
            requires
                cost == s * h + m * h * h,
                (n as real) * h == y - x,
        ;
    }
}

pub(super) proof fn mean(p: Polynomial, b: real, x: real, y: real, s: real)
    requires
        p.regular(b),
        abs(x) <= b,
        abs(y) <= b,
        s >= 0real,
        forall|t: real| abs(t) <= b ==> abs(#[trigger] (p.d)(t)) <= s,
    ensures
        abs((p.f)(y) - (p.f)(x)) <= s * abs(y - x),
{
    if x <= y {
        ordered(p, b, x, y, s);
    } else {
        ordered(p, b, y, x, s);
    }
}

} // verus!
