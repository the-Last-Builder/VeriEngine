//! Enclose a completed result between native endpoints. This works even
//! when the exact result has no native representation.
use super::*;
use verimath_check::model_proofs::analysis::{
    addition::*, cut::*, limits::*, positive::*, quotient::*, ring::*, root::*,
};

verus! {

pub open spec fn between(x: Cut, a: real, b: real) -> bool {
    x.wf() && Cut::point(a).le(x) && x.le(Cut::point(b))
}

pub proof fn trans(x: Cut, y: Cut, z: Cut)
    requires
        x.le(y),
        y.le(z),
    ensures
        x.le(z),
{
}

pub proof fn neg(x: Cut, a: real, b: real)
    requires
        between(x, a, b),
    ensures
        between(x.neg(), -b, -a),
{
    hide(Cut::wf);
    hide(Cut::le);
    lemma_neg(x);
    lemma_endpoints(x, a);
    lemma_endpoints(x, b);
    lemma_neg_order(x, -b);
    lemma_neg_order(x, -a);
    lemma_endpoints(x.neg(), -b);
    lemma_endpoints(x.neg(), -a);
}

pub proof fn shift(x: Cut, a: real, b: real, t: real)
    requires
        between(x, a, b),
    ensures
        between(x.add(Cut::point(t)), a + t, b + t),
{
    hide(Cut::wf);
    hide(Cut::le);
    lemma_point(a);
    lemma_point(b);
    lemma_point(t);
    let y = Cut::point(t);
    lemma_add(x, y);
    lemma_add_order(Cut::point(a), x, y);
    lemma_add_order(x, Cut::point(b), y);
    lemma_add_points(a, t);
    lemma_add_points(b, t);
}

pub proof fn positive(x: Cut, a: real, b: real, t: real)
    requires
        between(x, a, b),
        t >= 0real,
    ensures
        between(x.mul(Cut::point(t)), a * t, b * t),
{
    hide(Cut::wf);
    hide(Cut::le);
    lemma_point(a);
    lemma_point(b);
    lemma_point(t);
    let y = Cut::point(t);
    lemma_point_order(0real, t);
    lemma_mul(x, y);
    lemma_mul_order(Cut::point(a), x, y);
    lemma_mul_order(x, Cut::point(b), y);
    lemma_mul_points(a, t);
    lemma_mul_points(b, t);
}

pub proof fn multiple(x: Cut, t: real)
    requires
        x.wf(),
        x.nonnegative(),
    ensures
        x.mul(Cut::point(t)).abs() == x.mul(Cut::point(abs(t))),
{
    hide(Cut::wf);
    hide(Cut::le);
    lemma_point(t);
    lemma_abs_point(t);
    lemma_point(abs(t));
    lemma_point_order(0real, abs(t));
    lemma_mul(x, Cut::point(abs(t)));
    if t < 0real {
        lemma_point_order(0real, t);
        lemma_mul(x, Cut::point(t));
        lemma_mul_neg(x, Cut::point(t));
        lemma_abs(x.mul(Cut::point(t)));
    }
}

pub proof fn symmetric(x: Cut, z: real, t: real)
    requires
        between(x, z - z / 65536real, z + z / 65536real),
        z >= 0real,
    ensures
        ({
            let c = z * t;
            let d = abs(c) / 65536real;
            between(x.mul(Cut::point(t)), c - d, c + d)
        }),
{
    hide(Cut::wf);
    hide(Cut::le);
    let a = z - z / 65536real;
    let b = z + z / 65536real;
    positive(x, a, b, abs(t));
    assert(a * abs(t) == z * abs(t) - z * abs(t) / 65536real && b * abs(t) == z * abs(t) + z * abs(
        t,
    ) / 65536real) by (nonlinear_arith)
        requires
            a == z - z / 65536real,
            b == z + z / 65536real,
    ;
    budget::product(z, t);
    if t < 0real {
        neg(x.mul(Cut::point(abs(t))), a * abs(t), b * abs(t));
        lemma_point(abs(t));
        lemma_point(t);
        lemma_point_order(0real, t);
        lemma_abs_point(t);
        lemma_neg(Cut::point(t));
        lemma_mul_neg(x, Cut::point(abs(t)));
        assert(z * abs(t) == -(z * t)) by (nonlinear_arith)
            requires
                abs(t) == -t,
        ;
    }
}

pub proof fn absolute(x: Cut, c: real, d: real)
    requires
        between(x, c - d, c + d),
        d >= 0real,
    ensures
        between(x.abs(), abs(c) - d, abs(c) + d),
{
    hide(Cut::wf);
    hide(Cut::le);
    lemma_point_order(abs(c) - d, 0real);
    lemma_abs(x);
    if x.nonnegative() {
        lemma_point_order(c + d, abs(c) + d);
        if c < 0real {
            trans(Cut::point(0real), x, Cut::point(c + d));
            lemma_point_order(0real, c + d);
            trans(Cut::point(abs(c) - d), Cut::point(0real), x);
        }
        trans(x, Cut::point(c + d), Cut::point(abs(c) + d));
    } else {
        neg(x, c - d, c + d);
        lemma_point_order(-c + d, abs(c) + d);
        if c > 0real {
            lemma_point_order(0real, c - d);
            if c >= d {
                trans(Cut::point(0real), Cut::point(c - d), x);
            }
            trans(Cut::point(abs(c) - d), Cut::point(0real), x.abs());
        }
        trans(x.neg(), Cut::point(-c + d), Cut::point(abs(c) + d));
    }
}

pub proof fn difference(x: Cut, c: real, d: real, y: real)
    requires
        between(x, c - d, c + d),
        d >= 0real,
    ensures
        Cut::point(y).sub(x).abs().le(Cut::point(abs(y - c) + d)),
{
    hide(Cut::wf);
    hide(Cut::le);
    neg(x, c - d, c + d);
    shift(x.neg(), -c - d, -c + d, y);
    lemma_point(y);
    lemma_add(Cut::point(y), x.neg());
    absolute(Cut::point(y).sub(x), y - c, d);
}

} // verus!
