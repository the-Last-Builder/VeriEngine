//! Proof laws for completed real principal square roots and inverse-root cells.
use super::positive::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

proof fn square_gap(q: real, r: real) -> (t: real)
    requires
        q >= 0real,
        q * q < r,
    ensures
        q < t,
        t * t < r,
{
    let gap = r - q * q;
    let d = gap / (2real * q + gap + 1real);
    assert(0real < d < 1real && (2real * q + 1real) * d < gap) by (nonlinear_arith)
        requires
            gap > 0real,
            q >= 0real,
            d == gap / (2real * q + gap + 1real),
    ;
    assert((q + d) * (q + d) < r) by (nonlinear_arith)
        requires
            d < 1real,
            d > 0real,
            (2real * q + 1real) * d < r - q * q,
    ;
    q + d
}

/// Squaring reflects and preserves strict order on the nonnegative half line.
pub proof fn lemma_square_order(x: Cut, q: real)
    requires
        x.nonnegative(),
        x.wf(),
        q >= 0real,
    ensures
        x.product(x).above(q * q) == x.above(q),
{
    if x.above(q) {
        let p = cut_proofs::lemma_raise(x, q);
        assert(q * q < p * p) by (nonlinear_arith)
            requires
                0real <= q < p,
        ;
        lemma_product_intro(x, x, p, p, q * q);
    } else if x.product(x).above(q * q) {
        assert(q * q >= 0real) by (nonlinear_arith);
        let (a, b) = lemma_product_elim(x, x, q * q);
        cut_proofs::lemma_separate(x, a, q);
        cut_proofs::lemma_separate(x, b, q);
        assert(a * b < q * q) by (nonlinear_arith)
            requires
                0real < a < q,
                0real < b < q,
        ;
    }
}

proof fn sqrt_wf(x: Cut) -> (b: real)
    requires
        x.wf(),
        x.nonnegative(),
    ensures
        x.sqrt().wf(),
        x.sqrt().nonnegative(),
        b > 0real,
        !x.sqrt().above(b),
{
    let y = x.sqrt();
    let u = choose|u: real| !x.above(u);
    assert(u >= 0real);
    let b = u + 1real;
    assert(b * b > u) by (nonlinear_arith)
        requires
            b == u + 1real,
            u >= 0real,
    ;
    assert(!x.above(b * b) && !y.above(b));
    assert(y.above(-1real));
    assert forall|p: real, q: real| p < q && #[trigger] y.above(q) implies #[trigger] y.above(
        p,
    ) by {
        if p >= 0real {
            assert(p * p < q * q) by (nonlinear_arith)
                requires
                    0real <= p < q,
            ;
            assert(x.above(p * p));
        }
    }
    assert forall|q: real| y.above(q) implies #[trigger] y.extends(q) by {
        if q < 0real {
            cut_proofs::lemma_extend(y, q, q / 2real);
        } else {
            let r = cut_proofs::lemma_raise(x, q * q);
            let t = square_gap(q, r);
            assert(x.above(t * t));
            cut_proofs::lemma_extend(y, q, t);
        }
    }
    b
}

pub proof fn lemma_sqrt(x: Cut)
    requires
        x.wf(),
        x.nonnegative(),
    ensures
        x.sqrt().wf(),
        x.sqrt().nonnegative(),
        x.sqrt().product(x.sqrt()) == x,
        forall|z: Cut| z.wf() && z.nonnegative() && #[trigger] z.product(z) == x ==> z == x.sqrt(),
{
    let y = x.sqrt();
    let b = sqrt_wf(x);
    let square = y.product(y);
    lemma_product_nonnegative(y, y);
    assert forall|q: real| #[trigger] square.above(q) == #[trigger] x.above(q) by {
        if q < 0real {
            assert(Cut::point(0real).above(q));
        } else {
            if square.above(q) {
                let (a, c) = lemma_product_elim(y, y, q);
                assert(q < a * a || q < c * c) by (nonlinear_arith)
                    requires
                        q < a * c,
                ;
                assert(x.above(a * a) && x.above(c * c));
            } else if x.above(q) {
                // A bracket with error d on the root loses at most 2*b*d in
                // the square. Choose it from a strict margin on the target.
                let r = cut_proofs::lemma_raise(x, q);
                let d = (r - q) / (2real * b);
                assert(d > 0real && 2real * b * d == r - q) by (nonlinear_arith)
                    requires
                        b > 0real,
                        q < r,
                        d == (r - q) / (2real * b),
                ;
                let p = cut_proofs::lemma_bracket(y, d);
                assert(x.above(0real));
                assert(0real * 0real == 0real);
                cut_proofs::lemma_separate(y, 0real, p + d);
                cut_proofs::lemma_separate(y, p, b);
                // The upper endpoint can exceed b; use the smaller cap.
                let t = if p + d < b {
                    p + d
                } else {
                    b
                };
                assert(!y.above(t) && !x.above(t * t));
                cut_proofs::lemma_separate(x, r, t * t);
                assert(p > 0real && p * p > q) by (nonlinear_arith)
                    requires
                        0real <= q,
                        q < r,
                        0real < t <= b,
                        r < t * t,
                        p < t,
                        t <= p + d,
                        d > 0real,
                        2real * b * d == r - q,
                ;
                lemma_product_intro(y, y, p, p, q);
            }
        }
    }
    cut_proofs::lemma_ext(square, x);
    assert forall|z: Cut| z.wf() && z.nonnegative() && #[trigger] z.product(z) == x implies z
        == y by {
        assert forall|q: real| #[trigger] z.above(q) == #[trigger] y.above(q) by {
            if q >= 0real {
                lemma_square_order(z, q);
            }
        }
        cut_proofs::lemma_ext(z, y);
    }
}

pub proof fn lemma_inverse_root_order(x: Cut, q: real)
    requires
        x.wf(),
        x.above(0real),
        q > 0real,
    ensures
        x.reciprocal().sqrt().above(q) == x.below(1real / (q * q)),
        x.reciprocal().sqrt().below(q) == x.above(1real / (q * q)),
{
    let r = 1real / (q * q);
    assert(r > 0real && 1real / r == q * q) by (nonlinear_arith)
        requires
            q > 0real,
            r == 1real / (q * q),
    ;
    lemma_inverse_order(x, r);
    let y = x.reciprocal();
    lemma_reciprocal(x);
    assert(y.nonnegative());
    lemma_sqrt(y);
    let z = y.sqrt();
    if z.below(q) {
        let a = choose|a: real| a < q && !z.above(a);
        assert(a >= 0real && !y.above(a * a));
        assert(a * a < q * q) by (nonlinear_arith)
            requires
                0real <= a < q,
        ;
        assert(y.below(q * q));
    } else if y.below(q * q) {
        let b = choose|b: real| b < q * q && !y.above(b);
        let d = (q * q - b) / (2real * q);
        let a = q - d;
        assert(b >= 0real);
        assert(0real < a < q && b < a * a) by (nonlinear_arith)
            requires
                q > 0real,
                0real <= b < q * q,
                a == q - (q * q - b) / (2real * q),
        ;
        assert(!y.above(a * a) && !z.above(a));
        assert(z.below(q));
    }
}

pub proof fn lemma_inverse_root_cell()
    ensures
        ({
            let r = Cut::point(128real).reciprocal().sqrt();
            &&& r.wf()
            &&& r.above(23726565real / 268435456real)
            &&& r.below(23726567real / 268435456real)
        }),
{
    let x = Cut::point(128real);
    let a = 23726565real / 268435456real;
    let b = 23726567real / 268435456real;
    cut_proofs::lemma_point(128real);
    lemma_reciprocal(x);
    assert(x.reciprocal().nonnegative());
    lemma_sqrt(x.reciprocal());
    lemma_inverse_root_order(x, a);
    lemma_inverse_root_order(x, b);
    assert(1real / (b * b) < 128real && 128real < 1real / (a * a)) by (nonlinear_arith)
        requires
            b == 23726567real / 268435456real,
            a == 23726565real / 268435456real,
    ;
}

} // verus!
