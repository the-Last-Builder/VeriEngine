//! Proof laws for nonnegative `Cut` products and positive reciprocals.
use crate::model_proofs::analysis::cut as cut_proofs;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_product_intro(x: Cut, y: Cut, a: real, b: real, q: real)
    requires
        a > 0real,
        b > 0real,
        x.above(a),
        y.above(b),
        q < a * b,
    ensures
        x.product(y).above(q),
{
    reveal(Cut::product);
}

pub proof fn lemma_product_nonnegative(x: Cut, y: Cut)
    ensures
        x.product(y).nonnegative(),
{
    reveal(Cut::product);
}

pub proof fn lemma_product_elim(x: Cut, y: Cut, q: real) -> (pair: (real, real))
    requires
        q >= 0real,
        x.product(y).above(q),
    ensures
        ({
            let (a, b) = pair;
            &&& a > 0real && b > 0real
            &&& x.above(a) && y.above(b)
            &&& q < a * b
        }),
{
    reveal(Cut::product);
    choose|a: real, b: real|
        0real < a && 0real < b && #[trigger] x.above(a) && #[trigger] y.above(b) && q < a * b
}

pub proof fn lemma_product(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.nonnegative(),
        y.nonnegative(),
    ensures
        x.product(y).wf(),
        x.product(y).nonnegative(),
        x.product(y).above(0real) == (x.above(0real) && y.above(0real)),
        x.product(y) == y.product(x),
{
    let z = x.product(y);
    lemma_product_nonnegative(x, y);
    lemma_product_nonnegative(y, x);
    let u = choose|u: real| !x.above(u);
    let v = choose|v: real| !y.above(v);
    assert(u >= 0real && v >= 0real);
    assert(u * v >= 0real) by (nonlinear_arith)
        requires
            u >= 0real,
            v >= 0real,
    ;
    assert(!z.above(u * v)) by {
        if z.above(u * v) {
            let (a, b) = lemma_product_elim(x, y, u * v);
            cut_proofs::lemma_separate(x, a, u);
            cut_proofs::lemma_separate(y, b, v);
            assert(a * b <= u * v) by (nonlinear_arith)
                requires
                    0real < a < u,
                    0real < b < v,
            ;
        }
    }
    assert(z.above(-1real));
    assert forall|p: real, q: real| p < q && #[trigger] z.above(q) implies #[trigger] z.above(
        p,
    ) by {
        if p >= 0real {
            let (a, b) = lemma_product_elim(x, y, q);
            lemma_product_intro(x, y, a, b, p);
        }
    }
    assert forall|p: real| z.above(p) implies #[trigger] z.extends(p) by {
        if p < 0real {
            cut_proofs::lemma_extend(z, p, p / 2real);
        } else {
            let (a, b) = lemma_product_elim(x, y, p);
            let q = (p + a * b) / 2real;
            lemma_product_intro(x, y, a, b, q);
            cut_proofs::lemma_extend(z, p, q);
        }
    }
    if z.above(0real) {
        let (a, b) = lemma_product_elim(x, y, 0real);
        assert(x.above(0real) && y.above(0real));
    } else if x.above(0real) && y.above(0real) {
        let a = cut_proofs::lemma_raise(x, 0real);
        let b = cut_proofs::lemma_raise(y, 0real);
        assert(a * b > 0real) by (nonlinear_arith)
            requires
                a > 0real,
                b > 0real,
        ;
        lemma_product_intro(x, y, a, b, 0real);
    }
    assert forall|q: real| #[trigger] z.above(q) == #[trigger] y.product(x).above(q) by {
        if q >= 0real {
            if z.above(q) {
                let (a, b) = lemma_product_elim(x, y, q);
                assert(a * b == b * a) by (nonlinear_arith);
                lemma_product_intro(y, x, b, a, q);
            } else if y.product(x).above(q) {
                let (b, a) = lemma_product_elim(y, x, q);
                assert(a * b == b * a) by (nonlinear_arith);
                lemma_product_intro(x, y, a, b, q);
            }
        }
    }
    cut_proofs::lemma_ext(z, y.product(x));
}

/// Reciprocal bounds reverse strict inequalities. The zero test uses the
/// upper witness supplied by `wf`, not a division at zero.
pub proof fn lemma_inverse_order(x: Cut, q: real)
    requires
        x.wf(),
        x.above(0real),
        q > 0real,
    ensures
        x.reciprocal().above(1real / q) == x.below(q),
        x.reciprocal().below(1real / q) == x.above(q),
{
    let y = x.reciprocal();
    let r = 1real / q;
    assert(r > 0real) by (nonlinear_arith)
        requires
            q > 0real,
            r == 1real / q,
    ;
    if y.above(r) {
        let b = choose|b: real| 0real < b && !x.above(b) && r * b < 1real;
        assert(b < q) by (nonlinear_arith)
            requires
                q > 0real,
                r == 1real / q,
                r * b < 1real,
        ;
        assert(x.below(q));
    } else if x.below(q) {
        let b = choose|b: real| b < q && !x.above(b);
        cut_proofs::lemma_separate(x, 0real, b);
        assert(r * b < 1real) by (nonlinear_arith)
            requires
                q > 0real,
                r == 1real / q,
                b < q,
        ;
        assert(y.above(r));
    }
    if y.below(r) && !x.above(q) {
        let a = choose|a: real| a < r && !y.above(a);
        assert(a * q < 1real) by (nonlinear_arith)
            requires
                q > 0real,
                r == 1real / q,
                a < r,
        ;
        assert(y.above(a));
    } else if x.above(q) {
        let b = cut_proofs::lemma_raise(x, q);
        let a = 1real / b;
        assert(0real < a < r) by (nonlinear_arith)
            requires
                0real < q < b,
                a == 1real / b,
                r == 1real / q,
        ;
        if y.above(a) {
            let c = choose|c: real| 0real < c && !x.above(c) && a * c < 1real;
            cut_proofs::lemma_separate(x, b, c);
            assert(a * c > 1real) by (nonlinear_arith)
                requires
                    0real < b < c,
                    a == 1real / b,
            ;
        }
        assert(y.below(r));
    }
}

proof fn reciprocal_wf(x: Cut)
    requires
        x.wf(),
        x.above(0real),
    ensures
        x.reciprocal().wf(),
        x.reciprocal().above(0real),
{
    let y = x.reciprocal();
    let a = cut_proofs::lemma_raise(x, 0real);
    let b = choose|b: real| !x.above(b);
    cut_proofs::lemma_separate(x, a, b);
    assert(0real * b < 1real) by (nonlinear_arith);
    assert(y.above(0real));
    lemma_inverse_order(x, a);
    assert(!x.below(a)) by {
        if x.below(a) {
            let p = choose|p: real| p < a && !x.above(p);
            cut_proofs::lemma_separate(x, a, p);
        }
    }
    assert(!y.above(1real / a));
    assert forall|p: real, q: real| p < q && #[trigger] y.above(q) implies #[trigger] y.above(
        p,
    ) by {
        if p >= 0real {
            let t = choose|t: real| 0real < t && !x.above(t) && q * t < 1real;
            assert(p * t < 1real) by (nonlinear_arith)
                requires
                    p < q,
                    0real < t,
                    q * t < 1real,
            ;
        }
    }
    assert forall|p: real| y.above(p) implies #[trigger] y.extends(p) by {
        if p < 0real {
            cut_proofs::lemma_extend(y, p, 0real);
        } else {
            let t = choose|t: real| 0real < t && !x.above(t) && p * t < 1real;
            let q = (p + 1real / t) / 2real;
            assert(p < q && q * t < 1real) by (nonlinear_arith)
                requires
                    t > 0real,
                    p * t < 1real,
                    q == (p + 1real / t) / 2real,
            ;
            cut_proofs::lemma_extend(y, p, q);
        }
    }
}

pub proof fn lemma_reciprocal(x: Cut)
    requires
        x.wf(),
        x.above(0real),
    ensures
        x.reciprocal().wf(),
        x.reciprocal().above(0real),
        x.product(x.reciprocal()) == Cut::point(1real),
{
    reciprocal_wf(x);
    let a = cut_proofs::lemma_raise(x, 0real);
    let y = x.reciprocal();
    let z = x.product(y);
    lemma_product_nonnegative(x, y);
    assert forall|q: real| #[trigger] z.above(q) == (q < 1real) by {
        if q < 0real {
            assert(Cut::point(0real).above(q));
        }
        if z.above(q) && q >= 1real {
            let (s, t) = lemma_product_elim(x, y, q);
            let c = choose|c: real| 0real < c && !x.above(c) && t * c < 1real;
            cut_proofs::lemma_separate(x, s, c);
            assert(s * t < 1real) by (nonlinear_arith)
                requires
                    t > 0real,
                    s < c,
                    t * c < 1real,
            ;
        } else if 0real <= q < 1real {
            // A sufficiently narrow bracket gives p/(p+d) > q. Use a
            // strict lower bound on the reciprocal, not the endpoint itself.
            let d = (1real - q) * a;
            assert(d > 0real) by (nonlinear_arith)
                requires
                    q < 1real,
                    a > 0real,
                    d == (1real - q) * a,
            ;
            let p = cut_proofs::lemma_bracket(x, d);
            cut_proofs::lemma_separate(x, a, p + d);
            assert(p > 0real && q * (p + d) < p) by (nonlinear_arith)
                requires
                    0real <= q < 1real,
                    a > 0real,
                    a < p + d,
                    d == (1real - q) * a,
            ;
            let t = (q / p + 1real / (p + d)) / 2real;
            assert(0real < t && q < p * t && t * (p + d) < 1real) by (nonlinear_arith)
                requires
                    p > 0real,
                    d > 0real,
                    0real <= q,
                    q * (p + d) < p,
                    t == (q / p + 1real / (p + d)) / 2real,
            ;
            assert(y.above(t));
            lemma_product_intro(x, y, p, t, q);
        }
    }
    cut_proofs::lemma_ext(z, Cut::point(1real));
}

} // verus!
