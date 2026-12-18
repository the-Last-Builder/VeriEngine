//! Signed arithmetic on open cuts. A lower bound on a sum needs two lower
//! bounds; a lower bound on a negation needs a strict upper bound.
use super::*;

verus! {

impl Cut {
    #[verifier::opaque]
    pub open spec fn add(self, y: Cut) -> Cut {
        Cut {
            lower: ISet::new(
                |q: real|
                    exists|a: real, b: real| #[trigger]
                        self.above(a) && #[trigger] y.above(b) && q < a + b,
            ),
        }
    }

    #[verifier::opaque]
    pub open spec fn neg(self) -> Cut {
        Cut { lower: ISet::new(|q: real| self.below(-q)) }
    }

    pub open spec fn sub(self, y: Cut) -> Cut {
        self.add(y.neg())
    }
}

pub proof fn lemma_add_intro(x: Cut, y: Cut, a: real, b: real, q: real)
    requires
        x.wf(),
        y.wf(),
        x.above(a),
        y.above(b),
        q < a + b,
    ensures
        x.add(y).above(q),
{
    reveal(Cut::add);
}

pub proof fn lemma_add_elim(x: Cut, y: Cut, q: real) -> (pair: (real, real))
    requires
        x.wf(),
        y.wf(),
        x.add(y).above(q),
    ensures
        ({
            let (a, b) = pair;
            &&& x.above(a) && y.above(b)
            &&& q < a + b
        }),
{
    reveal(Cut::add);
    choose|a: real, b: real| #[trigger] x.above(a) && #[trigger] y.above(b) && q < a + b
}

pub proof fn lemma_add(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.add(y).wf(),
        x.add(y) == y.add(x),
{
    let z = x.add(y);
    let a = choose|a: real| x.above(a);
    let b = choose|b: real| y.above(b);
    lemma_add_intro(x, y, a, b, a + b - 1real);
    let u = choose|u: real| !x.above(u);
    let v = choose|v: real| !y.above(v);
    if z.above(u + v) {
        let (p, q) = lemma_add_elim(x, y, u + v);
        lemma_separate(x, p, u);
        lemma_separate(y, q, v);
    }
    assert forall|p: real, q: real| p < q && #[trigger] z.above(q) implies #[trigger] z.above(
        p,
    ) by {
        let (s, t) = lemma_add_elim(x, y, q);
        lemma_add_intro(x, y, s, t, p);
    }
    assert forall|p: real| z.above(p) implies #[trigger] z.extends(p) by {
        let (s, t) = lemma_add_elim(x, y, p);
        let q = (p + s + t) / 2real;
        lemma_add_intro(x, y, s, t, q);
        lemma_extend(z, p, q);
    }
    assert forall|q: real| #[trigger] z.above(q) == #[trigger] y.add(x).above(q) by {
        if z.above(q) {
            let (s, t) = lemma_add_elim(x, y, q);
            lemma_add_intro(y, x, t, s, q);
        } else if y.add(x).above(q) {
            let (t, s) = lemma_add_elim(y, x, q);
            lemma_add_intro(x, y, s, t, q);
        }
    }
    lemma_ext(z, y.add(x));
}

pub proof fn lemma_neg_order(x: Cut, q: real)
    requires
        x.wf(),
    ensures
        x.neg().above(q) == x.below(-q),
        x.neg().below(q) == x.above(-q),
{
    reveal(Cut::neg);
    let y = x.neg();
    if y.below(q) {
        let r = choose|r: real| r < q && !y.above(r);
        assert(!x.below(-r));
    } else if x.above(-q) {
        let a = lemma_raise(x, -q);
        if x.below(a) {
            let b = choose|b: real| b < a && !x.above(b);
            lemma_separate(x, a, b);
        }
        assert(!y.above(-a));
        assert(y.below(q));
    }
}

proof fn neg_wf(x: Cut)
    requires
        x.wf(),
    ensures
        x.neg().wf(),
{
    let y = x.neg();
    let a = choose|a: real| x.above(a);
    let b = choose|b: real| !x.above(b);
    reveal(Cut::neg);
    assert(y.above(-b - 1real));
    if y.above(-a) {
        let p = choose|p: real| p < a && !x.above(p);
        lemma_separate(x, a, p);
    }
    assert forall|p: real, q: real| p < q && #[trigger] y.above(q) implies #[trigger] y.above(
        p,
    ) by {
        let r = choose|r: real| r < -q && !x.above(r);
        assert(x.below(-p));
    }
    assert forall|p: real| y.above(p) implies #[trigger] y.extends(p) by {
        let r = choose|r: real| r < -p && !x.above(r);
        lemma_extend(y, p, (p - r) / 2real);
    }
}

pub proof fn lemma_neg(x: Cut)
    requires
        x.wf(),
    ensures
        x.neg().wf(),
        x.neg().neg() == x,
        x.add(x.neg()) == Cut::point(0real),
{
    let y = x.neg();
    neg_wf(x);
    assert forall|p: real| #[trigger] y.neg().above(p) == #[trigger] x.above(p) by {
        lemma_neg_order(y, p);
        lemma_neg_order(x, -p);
    }
    lemma_ext(y.neg(), x);
    let z = x.add(y);
    assert forall|q: real| #[trigger] z.above(q) == (q < 0real) by {
        if z.above(q) {
            let (a, b) = lemma_add_elim(x, y, q);
            lemma_neg_order(x, b);
            let r = choose|r: real| r < -b && !x.above(r);
            lemma_separate(x, a, r);
        } else if q < 0real {
            // Spend half the slack on the bracket and leave room for a
            // strict upper bound, even if its right endpoint equals x.
            let d = -q / 2real;
            let a = lemma_bracket(x, d);
            let b = -a - d - d / 2real;
            assert(x.below(-b));
            lemma_neg_order(x, b);
            lemma_add_intro(x, y, a, b, q);
        }
    }
    lemma_point(0real);
    lemma_ext(z, Cut::point(0real));
}

pub proof fn lemma_add_zero(x: Cut)
    requires
        x.wf(),
    ensures
        x.add(Cut::point(0real)) == x,
{
    let zero = Cut::point(0real);
    lemma_point(0real);
    assert forall|q: real| #[trigger] x.add(zero).above(q) == #[trigger] x.above(q) by {
        if x.add(zero).above(q) {
            let (a, b) = lemma_add_elim(x, zero, q);
            assert(q < a);
        } else if x.above(q) {
            let a = lemma_raise(x, q);
            lemma_add_intro(x, zero, a, (q - a) / 2real, q);
        }
    }
    lemma_ext(x.add(zero), x);
}

pub proof fn lemma_add_assoc(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
    ensures
        x.add(y.add(z)) == x.add(y).add(z),
{
    lemma_add(x, y);
    lemma_add(y, z);
    let left = x.add(y.add(z));
    let right = x.add(y).add(z);
    assert forall|q: real| #[trigger] left.above(q) == #[trigger] right.above(q) by {
        if left.above(q) {
            let (a, bc) = lemma_add_elim(x, y.add(z), q);
            let (b, c) = lemma_add_elim(y, z, bc);
            let ab = (q - c + a + b) / 2real;
            lemma_add_intro(x, y, a, b, ab);
            lemma_add_intro(x.add(y), z, ab, c, q);
        } else if right.above(q) {
            let (ab, c) = lemma_add_elim(x.add(y), z, q);
            let (a, b) = lemma_add_elim(x, y, ab);
            let bc = (q - a + b + c) / 2real;
            lemma_add_intro(y, z, b, c, bc);
            lemma_add_intro(x, y.add(z), a, bc, q);
        }
    }
    lemma_ext(left, right);
}

pub proof fn lemma_sub(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.sub(y).wf(),
        x.sub(y).add(y) == x,
{
    lemma_neg(y);
    lemma_add(x, y.neg());
    lemma_add(y, y.neg());
    lemma_add_assoc(x, y.neg(), y);
    lemma_add_zero(x);
}

proof fn add_monotone(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
        x.le(y),
    ensures
        x.add(z).le(y.add(z)),
{
    assert forall|q: real| x.add(z).above(q) implies y.add(z).above(q) by {
        let (a, b) = lemma_add_elim(x, z, q);
        lemma_add_intro(y, z, a, b, q);
    }
}

pub proof fn lemma_add_order(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
    ensures
        x.add(z).le(y.add(z)) == x.le(y),
{
    if x.le(y) {
        add_monotone(x, y, z);
    } else if x.add(z).le(y.add(z)) {
        lemma_neg(z);
        lemma_sub(x, z.neg());
        lemma_sub(y, z.neg());
        add_monotone(x.add(z), y.add(z), z.neg());
    }
}

pub proof fn lemma_add_points(a: real, b: real)
    ensures
        Cut::point(a).add(Cut::point(b)) == Cut::point(a + b),
        Cut::point(a).neg() == Cut::point(-a),
{
    let x = Cut::point(a);
    let y = Cut::point(b);
    lemma_point(a);
    lemma_point(b);
    lemma_point(a + b);
    lemma_point(-a);
    assert forall|q: real| #[trigger] x.add(y).above(q) == (q < a + b) by {
        if x.add(y).above(q) {
            let (u, v) = lemma_add_elim(x, y, q);
            assert(u < a && v < b);
        } else if q < a + b {
            let d = (a + b - q) / 3real;
            lemma_add_intro(x, y, a - d, b - d, q);
        }
    }
    lemma_ext(x.add(y), Cut::point(a + b));
    assert forall|q: real| #[trigger] x.neg().above(q) == (q < -a) by {
        lemma_neg_order(x, q);
    }
    lemma_ext(x.neg(), Cut::point(-a));
}

pub proof fn lemma_sub_order(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.sub(y).above(0real) == !x.le(y),
        x.sub(y).nonnegative() == y.le(x),
{
    let d = x.sub(y);
    let zero = Cut::point(0real);
    lemma_sub(x, y);
    lemma_point(0real);
    lemma_add_zero(y);
    lemma_add(zero, y);
    lemma_add_order(d, zero, y);
    lemma_add_order(zero, d, y);
    if !d.le(zero) {
        let p = choose|p: real| d.above(p) && !zero.above(p);
        assert(p >= 0real);
        assert(d.above(0real));
    }
}

pub proof fn lemma_neg_add(y: Cut, z: Cut)
    requires
        y.wf(),
        z.wf(),
    ensures
        y.neg().add(z.neg()) == y.add(z).neg(),
{
    lemma_neg(y);
    lemma_neg(z);
    lemma_add(y, z);
    lemma_neg(y.add(z));
    lemma_sub(y, z.neg());
    lemma_add_assoc(y.add(z).neg(), y.add(z), z.neg());
    lemma_add(y.add(z), y.add(z).neg());
    lemma_add_zero(z.neg());
    lemma_add(Cut::point(0real), z.neg());
    assert(y.add(z).neg().add(y) == z.neg());
    lemma_sub(y.add(z).neg(), y.neg());
    lemma_add(z.neg(), y.neg());
}

proof fn cancellation_control()
    ensures
        forall|x: Cut| x.wf() ==> #[trigger] x.add(Cut::point(-3real)).sub(Cut::point(-3real)) == x,
        ({
            let d = Cut::point(-5real).sub(Cut::point(-3real));
            &&& d == Cut::point(-2real)
            &&& d.above(-3real) && d.below(-1real)
            &&& !d.above(-2real) && !d.below(-2real)
        }),
{
    let t = Cut::point(-3real);
    lemma_point(-3real);
    lemma_neg(t);
    assert forall|x: Cut| x.wf() implies #[trigger] x.add(t).sub(t) == x by {
        lemma_sub(x, t.neg());
    }
    lemma_add_points(-3real, -2real);
    lemma_add_points(-5real, 3real);
    lemma_point(-2real);
}

} // verus!
