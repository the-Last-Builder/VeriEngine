//! Exact limits need not have a witness available to the native arithmetic solver.
//! A cut stores all strict lower bounds, never a chosen approximation. Its order
//! is inclusion; suprema are unions. Only the proofs below use infinite sets.
use vstd::prelude::*;

pub mod addition;
pub mod exponential;
pub mod limits;
pub mod logarithm;
pub mod multiplication;
pub mod native;
pub mod positive;
pub mod ring;
pub mod root;
pub mod series;

verus! {

/// An open lower cut of the native ordered field. Use `wf` at every boundary.
pub ghost struct Cut {
    pub lower: ISet<real>,
}

impl Cut {
    /// `q < self`. Nonmembership alone would mean only `self <= q`.
    pub open spec fn above(self, q: real) -> bool {
        self.lower.contains(q)
    }

    /// `self < q`, with room for an intervening nonmember.
    pub open spec fn below(self, q: real) -> bool {
        exists|r: real| r < q && !#[trigger] self.above(r)
    }

    // Keep density out of ordinary order reasoning: instantiating the
    // existential on its own witness would recursively generate more points.
    #[verifier::opaque]
    pub open spec fn extends(self, p: real) -> bool {
        exists|q: real| p < q && self.above(q)
    }

    pub open spec fn wf(self) -> bool {
        &&& exists|q: real| self.above(q)
        &&& exists|q: real| !self.above(q)
        &&& forall|p: real, q: real| p < q && #[trigger] self.above(q) ==> #[trigger] self.above(p)
        &&& forall|p: real| self.above(p) ==> #[trigger] self.extends(p)
    }

    pub open spec fn le(self, y: Cut) -> bool {
        forall|q: real| self.above(q) ==> y.above(q)
    }

    pub open spec fn point(x: real) -> Cut {
        Cut { lower: ISet::new(|q: real| q < x) }
    }

    pub open spec fn sup(s: ISet<Cut>) -> Cut {
        Cut { lower: ISet::new(|q: real| exists|x: Cut| s.contains(x) && x.above(q)) }
    }
}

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

pub open spec fn bounds(s: ISet<Cut>, u: Cut) -> bool {
    forall|x: Cut| #[trigger] s.contains(x) ==> x.le(u)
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
