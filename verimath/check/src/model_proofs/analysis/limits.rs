//! Proof laws for completed real limits, interval approximations, and grid cells.
use super::series;
use crate::model_proofs::analysis::cut as cut_proofs;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value;
use verimath_model::opspec::value::exponential::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_endpoints(x: Cut, a: real)
    requires
        x.wf(),
    ensures
        x.le(Cut::point(a)) == !x.above(a),
        Cut::point(a).le(x) == !x.below(a),
        (Cut::point(a).le(x) && x != Cut::point(a)) == x.above(a),
        (x.le(Cut::point(a)) && x != Cut::point(a)) == x.below(a),
{
    let y = Cut::point(a);
    cut_proofs::lemma_point(a);
    cut_proofs::lemma_order(x, y);
    if !x.above(a) {
        assert forall|q: real| x.above(q) implies y.above(q) by {
            cut_proofs::lemma_separate(x, q, a);
        }
    }
    if !y.le(x) {
        let q = choose|q: real| y.above(q) && !x.above(q);
        assert(q < a);
    }
}

pub proof fn lemma_point_order(a: real, b: real)
    ensures
        Cut::point(a).le(Cut::point(b)) == (a <= b),
        (Cut::point(a).le(Cut::point(b)) && Cut::point(a) != Cut::point(b)) == (a < b),
        (Cut::point(a) == Cut::point(b)) == (a == b),
{
    cut_proofs::lemma_point(a);
    lemma_endpoints(Cut::point(a), b);
}

proof fn limit_le(f: spec_fn(nat) -> real, x: Cut, y: Cut)
    requires
        converges(f, x),
        converges(f, y),
    ensures
        x.le(y),
{
    assert forall|p: real| x.above(p) implies y.above(p) by {
        if !y.above(p) {
            let q = cut_proofs::lemma_raise(x, p);
            let eps = (q - p) / 2real;
            assert(eventually_within(f, x, eps) && eventually_within(f, y, eps));
            let i = choose|i: nat| within(f, x, eps, i);
            let j = choose|j: nat| within(f, y, eps, j);
            let a = f(i + j);
            assert(x.below(a + eps) && y.above(a - eps));
            let r = choose|r: real| r < a + eps && !x.above(r);
            cut_proofs::lemma_separate(x, q, r);
            cut_proofs::lemma_separate(y, a - eps, p);
        }
    }
}

pub proof fn lemma_limit_unique(f: spec_fn(nat) -> real, x: Cut, y: Cut)
    requires
        converges(f, x),
        converges(f, y),
    ensures
        x == y,
{
    limit_le(f, x, y);
    limit_le(f, y, x);
    cut_proofs::lemma_order(x, y);
}

proof fn grid_width(n: nat)
    ensures
        pow2(n) > n,
        value::two(-(n as int)) > 0real,
    decreases n,
{
    lemma_pow2_pos(n);
    if n > 0 {
        grid_width((n - 1) as nat);
        lemma_pow2_unfold(n);
        assert(1real / pow2(n) as real > 0real) by (nonlinear_arith)
            requires
                pow2(n) as real > 0real,
        ;
    }
}

pub proof fn lemma_approximation(x: Cut, n: nat)
    requires
        x.wf(),
    ensures
        x.above(approximation(x, n)),
        !x.above(approximation(x, n) + value::two(-(n as int))),
{
    grid_width(n);
    let d = value::two(-(n as int));
    let p = cut_proofs::lemma_bracket(x, d);
    // A bracket of width d crosses at most one interior grid line.
    let i = (p / d).floor();
    let a = i as real * d;
    assert(a <= p < a + d) by (nonlinear_arith)
        requires
            d > 0real,
            a == i as real * d,
            p / d >= i as real,
            p / d < i as real + 1real,
    ;
    let k = if x.above(a + d) {
        i + 1
    } else {
        i
    };
    assert((i + 1) as real * d == a + d) by (nonlinear_arith)
        requires
            a == i as real * d,
            (i + 1) as real == i as real + 1real,
    ;
    assert(x.above(a) && !x.above(a + d + d));
    assert(in_cell(x, d, k));
    assert(exists|j: int| #[trigger] in_cell(x, d, j));
}

pub proof fn lemma_approximation_limit(x: Cut)
    requires
        x.wf(),
    ensures
        converges(|n: nat| approximation(x, n), x),
{
    let f = |n: nat| approximation(x, n);
    assert forall|eps: real| eps > 0real implies #[trigger] eventually_within(f, x, eps) by {
        let n = (1real / eps).floor() as nat + 1;
        assert forall|m: nat| m >= n implies x.above(#[trigger] f(m) - eps) && x.below(
            f(m) + eps,
        ) by {
            grid_width(m);
            let d = value::two(-(m as int));
            assert(d < eps) by (nonlinear_arith)
                requires
                    eps > 0real,
                    pow2(m) as real > 1real / eps,
                    d == 1real / pow2(m) as real,
            ;
            lemma_approximation(x, m);
            assert(!x.above(f(m) + d));
        }
        assert(within(f, x, eps, n));
    }
}

/// Every common point is a limit of the same sequence of left endpoints.
proof fn common_limit(lo: spec_fn(nat) -> real, hi: spec_fn(nat) -> real, x: Cut)
    requires
        common(lo, hi, x),
        forall|i: nat, j: nat| i <= j ==> #[trigger] lo(i) <= #[trigger] lo(j),
        forall|eps: real| eps > 0real ==> #[trigger] narrower_than(lo, hi, eps),
    ensures
        converges(lo, x),
{
    assert forall|eps: real| eps > 0real implies #[trigger] eventually_within(lo, x, eps) by {
        assert(narrower_than(lo, hi, eps));
        let n = choose|n: nat| #[trigger] hi(n) - lo(n) < eps;
        assert forall|m: nat| m >= n implies x.above(#[trigger] lo(m) - eps) && x.below(
            lo(m) + eps,
        ) by {
            assert(!x.below(lo(m)) && !x.above(hi(n)));
            assert(hi(n) < lo(m) + eps);
        }
        assert(within(lo, x, eps, n));
    }
}

/// Closed intervals may degenerate to singletons. With nesting it suffices
/// that some interval is narrower than each positive tolerance.
pub proof fn lemma_nested_intervals(lo: spec_fn(nat) -> real, hi: spec_fn(nat) -> real) -> (x: Cut)
    requires
        forall|i: nat| #![trigger lo(i)] #![trigger hi(i)] lo(i) <= hi(i),
        forall|i: nat, j: nat| i <= j ==> #[trigger] lo(i) <= #[trigger] lo(j),
        forall|i: nat, j: nat| i <= j ==> #[trigger] hi(j) <= #[trigger] hi(i),
        forall|eps: real| eps > 0real ==> #[trigger] narrower_than(lo, hi, eps),
    ensures
        common(lo, hi, x),
        converges(lo, x),
        forall|y: Cut| #[trigger] common(lo, hi, y) ==> y == x,
{
    let s = ISet::new(|v: Cut| exists|i: nat| v == Cut::point(#[trigger] lo(i)));
    let z = Cut::sup(s);
    assert forall|v: Cut| #[trigger] s.contains(v) implies v.wf() by {
        let i = choose|i: nat| v == Cut::point(#[trigger] lo(i));
        cut_proofs::lemma_point(lo(i));
    }
    assert forall|j: nat| #[trigger] bounds(s, Cut::point(hi(j))) by {
        assert forall|v: Cut| #[trigger] s.contains(v) implies v.le(Cut::point(hi(j))) by {
            let i = choose|i: nat| v == Cut::point(#[trigger] lo(i));
            assert(lo(i) <= hi(j));
            lemma_point_order(lo(i), hi(j));
        }
    }
    cut_proofs::lemma_point(hi(0));
    assert(s.contains(Cut::point(lo(0))));
    cut_proofs::lemma_sup(s, Cut::point(lo(0)), Cut::point(hi(0)));
    assert forall|i: nat|
        #![trigger lo(i)]
        #![trigger hi(i)]
        !z.below(lo(i)) && !z.above(hi(i)) by {
        assert(s.contains(Cut::point(lo(i))));
        assert(bounds(s, Cut::point(hi(i))));
        lemma_endpoints(z, lo(i));
        lemma_endpoints(z, hi(i));
    }
    common_limit(lo, hi, z);
    assert forall|y: Cut| #[trigger] common(lo, hi, y) implies y == z by {
        common_limit(lo, hi, y);
        lemma_limit_unique(lo, y, z);
    }
    z
}

pub proof fn lemma_taylor_limit(a: real)
    requires
        a >= 0real,
    ensures
        ({
            let f = |n: nat| poly(a, n);
            let x = Cut::point(a).exp_nonnegative();
            &&& converges(f, x)
            &&& forall|y: Cut| #[trigger] converges(f, y) ==> y == x
        }),
{
    cut_proofs::lemma_point(a);
    lemma_point_order(0real, a);
    series::lemma_series(Cut::point(a));
    let x = Cut::point(a).exp_nonnegative();
    let f = |n: nat| poly(a, n);
    assert forall|eps: real| eps > 0real implies #[trigger] eventually_within(f, x, eps) by {
        let n = series::lemma_series_limit(a, eps);
        assert forall|m: nat| m >= n implies x.above(#[trigger] f(m) - eps) && x.below(
            f(m) + eps,
        ) by {
            assert(!x.below(poly(a, m)));
        }
        assert(within(f, x, eps, n));
    }
    assert forall|y: Cut| #[trigger] converges(f, y) implies y == x by {
        lemma_limit_unique(f, y, x);
    }
}

} // verus!
