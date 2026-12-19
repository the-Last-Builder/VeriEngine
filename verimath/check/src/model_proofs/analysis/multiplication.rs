//! Proof laws for nonnegative `Cut` multiplication, inverses, and inverse square roots.
use super::positive::*;
use super::root::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

// Replace a factor by a strict lower bound without losing the target.
proof fn shrink_factor(q: real, a: real, b: real) -> (t: real)
    requires
        0real <= q < a * b,
        a > 0real,
    ensures
        0real < t < b,
        q < a * t,
{
    let t = (q / a + b) / 2real;
    assert(0real < t < b && q < a * t) by (nonlinear_arith)
        requires
            0real <= q < a * b,
            a > 0real,
            t == (q / a + b) / 2real,
    ;
    t
}

proof fn regroup(x: Cut, y: Cut, z: Cut)
    ensures
        x.product(y).product(z).le(x.product(y.product(z))),
{
    lemma_product_nonnegative(x, y.product(z));
    assert forall|q: real| x.product(y).product(z).above(q) implies x.product(y.product(z)).above(
        q,
    ) by {
        if q >= 0real {
            let (p, c) = lemma_product_elim(x.product(y), z, q);
            let (a, b) = lemma_product_elim(x, y, p);
            assert(q < a * (b * c)) by (nonlinear_arith)
                requires
                    q < p * c,
                    p < a * b,
                    c > 0real,
            ;
            let t = shrink_factor(q, a, b * c);
            lemma_product_intro(y, z, b, c, t);
            lemma_product_intro(x, y.product(z), a, t, q);
        }
    }
}

pub proof fn lemma_product_assoc(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
        x.nonnegative(),
        y.nonnegative(),
        z.nonnegative(),
    ensures
        x.product(y).product(z) == x.product(y.product(z)),
{
    lemma_product(x, y);
    lemma_product(y, z);
    lemma_product(x.product(y), z);
    lemma_product(x, y.product(z));
    regroup(x, y, z);
    regroup(z, y, x);
    cut_proofs::lemma_order(x.product(y).product(z), x.product(y.product(z)));
}

pub proof fn lemma_product_one(x: Cut)
    requires
        x.wf(),
        x.nonnegative(),
    ensures
        x.product(Cut::point(1real)) == x,
{
    let one = Cut::point(1real);
    lemma_product_nonnegative(x, one);
    assert forall|q: real| #[trigger] x.product(one).above(q) == #[trigger] x.above(q) by {
        if q >= 0real {
            if x.product(one).above(q) {
                let (a, b) = lemma_product_elim(x, one, q);
                assert(q < a) by (nonlinear_arith)
                    requires
                        a > 0real,
                        b < 1real,
                        q < a * b,
                ;
            } else if x.above(q) {
                let a = cut_proofs::lemma_raise(x, q);
                let b = shrink_factor(q, a, 1real);
                lemma_product_intro(x, one, a, b, q);
            }
        }
    }
    cut_proofs::lemma_ext(x.product(one), x);
}

pub proof fn lemma_product_points(a: real, b: real)
    requires
        a >= 0real,
        b >= 0real,
    ensures
        Cut::point(a).product(Cut::point(b)) == Cut::point(a * b),
{
    let x = Cut::point(a);
    let y = Cut::point(b);
    lemma_product_nonnegative(x, y);
    assert(a * b >= 0real) by (nonlinear_arith)
        requires
            a >= 0real,
            b >= 0real,
    ;
    assert forall|q: real| #[trigger] x.product(y).above(q) == (q < a * b) by {
        if q >= 0real {
            if x.product(y).above(q) {
                let (s, t) = lemma_product_elim(x, y, q);
                assert(s * t < a * b) by (nonlinear_arith)
                    requires
                        0real < s < a,
                        0real < t < b,
                ;
            } else if q < a * b {
                assert(a > 0real) by (nonlinear_arith)
                    requires
                        a >= 0real,
                        a * b > 0real,
                ;
                let t = shrink_factor(q, a, b);
                assert(a * t == t * a) by (nonlinear_arith);
                let s = shrink_factor(q, t, a);
                assert(s * t == t * s) by (nonlinear_arith);
                lemma_product_intro(x, y, s, t, q);
            }
        }
    }
    cut_proofs::lemma_ext(x.product(y), Cut::point(a * b));
}

proof fn multiply_le(x: Cut, y: Cut, z: Cut)
    requires
        x.le(y),
    ensures
        x.product(z).le(y.product(z)),
{
    lemma_product_nonnegative(y, z);
    assert forall|q: real| x.product(z).above(q) implies y.product(z).above(q) by {
        if q >= 0real {
            let (a, b) = lemma_product_elim(x, z, q);
            lemma_product_intro(y, z, a, b, q);
        }
    }
}

proof fn unscale(x: Cut, z: Cut)
    requires
        x.wf(),
        x.nonnegative(),
        z.wf(),
        z.above(0real),
    ensures
        x.product(z).product(z.reciprocal()) == x,
{
    lemma_reciprocal(z);
    lemma_product_assoc(x, z, z.reciprocal());
    lemma_product_one(x);
}

pub proof fn lemma_product_order(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
        x.nonnegative(),
        y.nonnegative(),
        z.nonnegative(),
    ensures
        x.le(y) ==> x.product(z).le(y.product(z)),
        z.above(0real) ==> (x.le(y) == x.product(z).le(y.product(z))),
{
    if x.le(y) {
        multiply_le(x, y, z);
    } else if z.above(0real) && x.product(z).le(y.product(z)) {
        multiply_le(x.product(z), y.product(z), z.reciprocal());
        unscale(x, z);
        unscale(y, z);
    }
}

pub proof fn lemma_product_cancel(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
        x.nonnegative(),
        y.nonnegative(),
        z.above(0real),
    ensures
        (x.product(z) == y.product(z)) == (x == y),
{
    unscale(x, z);
    unscale(y, z);
}

pub proof fn lemma_inverse_product(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.above(0real),
        y.above(0real),
    ensures
        x.product(y).reciprocal() == x.reciprocal().product(y.reciprocal()),
{
    let z = x.product(y);
    let a = x.reciprocal();
    let b = y.reciprocal();
    lemma_product(x, y);
    lemma_reciprocal(z);
    lemma_reciprocal(x);
    lemma_reciprocal(y);
    unscale(x, y);
    lemma_product(a, b);
    lemma_product_assoc(z, b, a);
    assert(z.product(a.product(b)) == Cut::point(1real));
    lemma_product(z, a.product(b));
    lemma_product(z, z.reciprocal());
    lemma_product_cancel(z.reciprocal(), a.product(b), z);
}

pub proof fn lemma_inverse_inverse(x: Cut)
    requires
        x.wf(),
        x.above(0real),
    ensures
        x.reciprocal().reciprocal() == x,
{
    let y = x.reciprocal();
    lemma_reciprocal(x);
    lemma_reciprocal(y);
    lemma_product(y, y.reciprocal());
    lemma_product_cancel(x, y.reciprocal(), y);
}

pub proof fn lemma_inverse_sqrt(x: Cut)
    requires
        x.wf(),
        x.above(0real),
    ensures
        x.sqrt().reciprocal() == x.reciprocal().sqrt(),
{
    lemma_sqrt(x);
    lemma_reciprocal(x);
    lemma_sqrt(x.reciprocal());
    let y = x.sqrt();
    assert(0real * 0real == 0real);
    lemma_reciprocal(y);
    lemma_inverse_product(y, y);
    assert(y.reciprocal().nonnegative());
    assert(y.reciprocal().product(y.reciprocal()) == x.reciprocal());
}

/// The reciprocal of the positive root itself inhabits the open scale cell.
pub proof fn lemma_inverse_sqrt_cell()
    ensures
        ({
            let r = Cut::point(128real).sqrt().reciprocal();
            &&& r.wf()
            &&& r.above(23726565real / 268435456real)
            &&& r.below(23726567real / 268435456real)
        }),
{
    cut_proofs::lemma_point(128real);
    lemma_inverse_sqrt(Cut::point(128real));
    lemma_inverse_root_cell();
}

} // verus!
