//! The nonnegative exponential is the supremum of finite Taylor sums.
//! Both the argument and the degree may vary. No native limit witness or
//! continuity premise is needed, even when the argument is not a point.
use super::*;
use crate::opspec::value::exponential::*;

verus! {

// Zero is always available, including at the endpoint of the half-line.
// Other arguments are strictly inside the cut so a sum can be split later.
pub open spec fn sample(x: Cut, t: real) -> bool {
    t == 0real || (0real < t && x.above(t))
}

spec fn sums(x: Cut) -> ISet<Cut> {
    ISet::new(
        |y: Cut| exists|a: real, n: nat| sample(x, a) && y == Cut::point(#[trigger] poly(a, n)),
    )
}

impl Cut {
    /// Taylor extension on the nonnegative half-line only.
    pub closed spec fn exp_nonnegative(self) -> Cut {
        Cut::sup(sums(self))
    }
}

pub open spec fn upper(a: real, n: nat) -> real {
    poly(a, n) + 2real * term(a, n + 1)
}

pub proof fn lemma_linear_terms(a: real)
    ensures
        poly(a, 0) == 1real,
        term(a, 1) == a,
        poly(a, 1) == 1real + a,
{
    poly_step(a, 1);
}

proof fn finite_bound(a: real, b: real, m: nat, n: nat)
    requires
        0real <= a <= b,
        2real * b <= (n + 2) as real,
    ensures
        poly(a, m) <= upper(b, n),
{
    let k = if m < n {
        n
    } else {
        m
    };
    poly_monotone(a, b, m, k);
    poly_tail(b, n, k);
}

pub proof fn lemma_series_intro(x: Cut, a: real, n: nat, q: real)
    requires
        sample(x, a),
        q < poly(a, n),
    ensures
        x.exp_nonnegative().above(q),
{
    let y = Cut::point(poly(a, n));
    assert(sums(x).contains(y));
    assert(y.above(q));
}

pub proof fn lemma_series_elim(x: Cut, q: real) -> (r: (real, nat))
    requires
        x.exp_nonnegative().above(q),
    ensures
        sample(x, r.0),
        q < poly(r.0, r.1),
{
    let z = choose|z: Cut| sums(x).contains(z) && z.above(q);
    let (a, n) = choose|a: real, n: nat| sample(x, a) && z == Cut::point(#[trigger] poly(a, n));
    assert(q < poly(a, n));
    (a, n)
}

/// Every finite truncation at an enclosed argument admits the same upper
/// bound, including those of lower degree than the chosen approximation.
pub proof fn lemma_series_upper(x: Cut, b: real, n: nat)
    requires
        x.wf(),
        x.nonnegative(),
        b >= 0real,
        !x.above(b),
        2real * b <= (n + 2) as real,
    ensures
        x.exp_nonnegative().wf(),
        x.exp_nonnegative().le(Cut::point(upper(b, n))),
        Cut::point(1real).le(x.exp_nonnegative()),
        x.exp_nonnegative().above(0real),
{
    let s = sums(x);
    let one = Cut::point(1real);
    let cap = Cut::point(upper(b, n));
    lemma_linear_terms(0real);
    lemma_point(upper(b, n));
    assert(s.contains(Cut::point(poly(0real, 0))));
    assert forall|z: Cut| #[trigger] s.contains(z) implies z.wf() && z.le(cap) by {
        let (a, m) = choose|a: real, m: nat| sample(x, a) && z == Cut::point(#[trigger] poly(a, m));
        if a != 0real {
            lemma_separate(x, a, b);
        }
        finite_bound(a, b, m, n);
        lemma_point(poly(a, m));
        assert forall|q: real| z.above(q) implies cap.above(q) by {
            assert(q < poly(a, m));
        }
    }
    assert(bounds(s, cap));
    lemma_sup(s, one, cap);
    assert(one.le(Cut::sup(s)));
    lemma_series_intro(x, 0real, 0, 0real);
}

pub proof fn lemma_series(x: Cut)
    requires
        x.wf(),
        x.nonnegative(),
    ensures
        x.exp_nonnegative().wf(),
        Cut::point(1real).le(x.exp_nonnegative()),
        x.exp_nonnegative().above(0real),
{
    let b = choose|b: real| !x.above(b);
    assert(b >= 0real);
    let n = (2real * b).floor() as nat;
    lemma_series_upper(x, b, n);
}

pub proof fn lemma_series_mono(x: Cut, y: Cut)
    requires
        x.le(y),
    ensures
        x.exp_nonnegative().le(y.exp_nonnegative()),
{
    assert forall|q: real| x.exp_nonnegative().above(q) implies y.exp_nonnegative().above(q) by {
        let (a, n) = lemma_series_elim(x, q);
        lemma_series_intro(y, a, n, q);
    }
}

// A strict polynomial inequality still holds a little to the left. The
// finite product bound controls P_n(a) by P_n(a-h) * (1 + 2h).
proof fn shift_left(a: real, n: nat, q: real) -> (p: real)
    requires
        0real < a,
        q < poly(a, n),
    ensures
        0real <= p < a,
        q < poly(p, n),
{
    poly_monotone(a, a, n, n);
    let v = poly(a, n);
    let gap = (v - q) / (4real * v);
    assert(0real < gap && 2real * v * gap < v - q) by (nonlinear_arith)
        requires
            v >= 1real,
            q < v,
            gap == (v - q) / (4real * v),
    ;
    let h = if a < gap && a < 1real {
        a
    } else if gap < 1real {
        gap
    } else {
        1real
    };
    let p = a - h;
    assert(0real < h <= 1real && h <= gap && h <= a);
    poly_product(p, h, n);
    poly_monotone(p, a, n, n);
    finite_bound(h, h, n, 0);
    lemma_linear_terms(h);
    let w = poly(p, n);
    assert(q < w) by (nonlinear_arith)
        requires
            v <= w * poly(h, n),
            1real <= w <= v,
            poly(h, n) <= 1real + 2real * h,
            2real * v * gap < v - q,
            h <= gap,
    ;
    p
}

/// Transfer at a closed lower endpoint. Merely rounding an interior sample
/// and passing to a limit would not preserve strict inequalities at a tie.
pub proof fn lemma_series_lower(x: Cut, a: real, n: nat)
    requires
        0real <= a,
        !x.below(a),
    ensures
        Cut::point(poly(a, n)).le(x.exp_nonnegative()),
{
    assert forall|q: real| Cut::point(poly(a, n)).above(q) implies x.exp_nonnegative().above(q) by {
        if a == 0real {
            lemma_series_intro(x, a, n, q);
        } else {
            let p = shift_left(a, n, q);
            assert(x.above(p));
            lemma_series_intro(x, p, n, q);
        }
    }
}

pub proof fn lemma_exp_bounds(x: Cut, a: real, b: real, n: nat)
    requires
        x.wf(),
        x.nonnegative(),
        0real <= a <= b,
        !x.below(a),
        !x.above(b),
        2real * b <= (n + 2) as real,
    ensures
        x.exp_nonnegative().wf(),
        Cut::point(poly(a, n)).le(x.exp_nonnegative()),
        x.exp_nonnegative().le(Cut::point(upper(b, n))),
{
    lemma_series_lower(x, a, n);
    lemma_series_upper(x, b, n);
}

pub proof fn lemma_series_zero()
    ensures
        Cut::point(0real).exp_nonnegative() == Cut::point(1real),
{
    let x = Cut::point(0real);
    lemma_point(0real);
    lemma_point(1real);
    lemma_linear_terms(0real);
    lemma_series_upper(x, 0real, 0);
    lemma_order(x.exp_nonnegative(), Cut::point(1real));
}

/// At every native point the extension is the actual limit of its Taylor
/// sequence, not just a value lying below one chosen truncation bound.
pub proof fn lemma_series_limit(a: real, eps: real) -> (n: nat)
    requires
        a >= 0real,
        eps > 0real,
    ensures
        forall|m: nat|
            m >= n ==> ({
                let y = Cut::point(a).exp_nonnegative();
                &&& !y.below(#[trigger] poly(a, m))
                &&& y.below(poly(a, m) + eps)
            }),
{
    let x = Cut::point(a);
    let y = x.exp_nonnegative();
    lemma_point(a);
    lemma_series(x);
    let p = lemma_bracket(y, eps);
    let (b, n) = lemma_series_elim(x, p);
    assert forall|m: nat| m >= n implies !y.below(#[trigger] poly(a, m)) && y.below(
        poly(a, m) + eps,
    ) by {
        poly_monotone(b, a, n, m);
        lemma_series_lower(x, a, m);
        if y.below(poly(a, m)) {
            let r = choose|r: real| r < poly(a, m) && !y.above(r);
            assert(Cut::point(poly(a, m)).above(r));
        }
        assert(p + eps < poly(a, m) + eps);
    }
    n
}

} // verus!
