//! Proof laws for completed real (`Cut`) order, extensionality, points, and suprema.
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_extend(x: Cut, p: real, q: real)
    requires
        p < q,
        x.above(q),
    ensures
        x.extends(p),
{
    reveal(Cut::extends);
}

pub proof fn lemma_raise(x: Cut, p: real) -> (q: real)
    requires
        x.wf(),
        x.above(p),
    ensures
        p < q,
        x.above(q),
{
    assert(x.extends(p));
    reveal(Cut::extends);
    choose|q: real| p < q && x.above(q)
}

pub proof fn lemma_ext(x: Cut, y: Cut)
    requires
        forall|p: real| #[trigger] x.above(p) == #[trigger] y.above(p),
    ensures
        x == y,
{
    assert forall|p: real| x.lower.contains(p) == y.lower.contains(p) by {
        assert(x.above(p) == y.above(p));
    }
    assert(x.lower =~= y.lower);
}

pub proof fn lemma_point(x: real)
    ensures
        Cut::point(x).wf(),
        forall|q: real| #[trigger] Cut::point(x).above(q) == (q < x),
        forall|q: real| #[trigger] Cut::point(x).below(q) == (x < q),
{
    let a = Cut::point(x);
    assert(a.above(x - 1real) && !a.above(x));
    assert forall|p: real| a.above(p) implies #[trigger] a.extends(p) by {
        lemma_extend(a, p, (p + x) / 2real);
    }
    assert forall|q: real| #[trigger] a.below(q) == (x < q) by {
        if a.below(q) {
            let r = choose|r: real| r < q && !a.above(r);
            assert(x <= r);
        }
    }
}

pub proof fn lemma_order(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.le(y) || y.le(x),
        x.le(y) && y.le(x) ==> x == y,
{
    if !x.le(y) && !y.le(x) {
        let p = choose|p: real| x.above(p) && !y.above(p);
        let q = choose|q: real| y.above(q) && !x.above(q);
        lemma_separate(x, p, q);
        lemma_separate(y, q, p);
    }
    if x.le(y) && y.le(x) {
        lemma_ext(x, y);
    }
}

pub proof fn lemma_separate(x: Cut, p: real, q: real)
    requires
        x.wf(),
        x.above(p),
        !x.above(q),
    ensures
        p < q,
{
}

proof fn sup_order(s: ISet<Cut>)
    ensures
        bounds(s, Cut::sup(s)),
        forall|u: Cut| #[trigger] bounds(s, u) ==> Cut::sup(s).le(u),
{
    let z = Cut::sup(s);
    assert forall|x: Cut| #[trigger] s.contains(x) implies x.le(z) by {
        assert forall|q: real| x.above(q) implies z.above(q) by {
            assert(exists|v: Cut| s.contains(v) && v.above(q));
        }
    }
    assert forall|u: Cut| #[trigger] bounds(s, u) implies z.le(u) by {
        assert forall|q: real| z.above(q) implies u.above(q) by {
            let x = choose|x: Cut| s.contains(x) && x.above(q);
            assert(x.le(u));
        }
    }
}

/// Unlike a maximum, the least upper bound need not belong to the family.
pub proof fn lemma_sup(s: ISet<Cut>, member: Cut, cap: Cut)
    requires
        s.contains(member),
        forall|x: Cut| #[trigger] s.contains(x) ==> x.wf(),
        cap.wf(),
        bounds(s, cap),
    ensures
        Cut::sup(s).wf(),
        bounds(s, Cut::sup(s)),
        forall|u: Cut| #[trigger] bounds(s, u) ==> Cut::sup(s).le(u),
{
    let z = Cut::sup(s);
    sup_order(s);
    assert forall|p: real| z.above(p) implies #[trigger] z.extends(p) by {
        let x = choose|x: Cut| s.contains(x) && x.above(p);
        let q = lemma_raise(x, p);
        assert(x.le(z));
        lemma_extend(z, p, q);
    }
    assert(member.le(z) && z.le(cap));
    let a = choose|a: real| member.above(a);
    let b = choose|b: real| !cap.above(b);
    assert(z.above(a) && !z.above(b));
    assert forall|p: real, q: real| p < q && #[trigger] z.above(q) implies #[trigger] z.above(
        p,
    ) by {
        let x = choose|x: Cut| s.contains(x) && x.above(q);
        assert(x.above(p));
    }
}

// Find two neighboring samples that straddle the boundary. This induction
// needs no assumption about how accurately a particular real can be computed.
proof fn bracket_steps(x: Cut, a: real, d: real, n: nat) -> (p: real)
    requires
        x.above(a),
        !x.above(a + n as real * d),
    ensures
        x.above(p),
        !x.above(p + d),
    decreases n,
{
    if n == 0 {
        assert(n as real * d == 0real) by (nonlinear_arith)
            requires
                n as real == 0real,
        ;
    }
    assert(n > 0);
    let m = (n - 1) as nat;
    let prev = a + m as real * d;
    assert(prev + d == a + n as real * d) by (nonlinear_arith)
        requires
            m as real + 1real == n as real,
            prev == a + m as real * d,
    ;
    if x.above(prev) {
        prev
    } else {
        bracket_steps(x, a, d, m)
    }
}

pub proof fn lemma_bracket(x: Cut, d: real) -> (p: real)
    requires
        x.wf(),
        d > 0real,
    ensures
        x.above(p),
        !x.above(p + d),
{
    let a = choose|a: real| x.above(a);
    let b = choose|b: real| !x.above(b);
    lemma_separate(x, a, b);
    let n = ((b - a) / d).floor() as nat + 1;
    assert((b - a) / d < n as real);
    assert(a + n as real * d > b) by (nonlinear_arith)
        requires
            d > 0real,
            (b - a) / d < n as real,
    ;
    assert(!x.above(a + n as real * d));
    bracket_steps(x, a, d, n)
}

} // verus!
