//! Absolute perturbations of completed reals, including shifts chosen
//! from rounded values. Bounds are closed at both endpoints.
pub use verimath_check::model_proofs::analysis::{
    addition::*, cut::*, limits::*, quotient::*, ring::*,
};
pub use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

pub open spec fn pt(x: real) -> Cut {
    Cut::point(x)
}

pub open spec fn near(x: Cut, y: Cut, e: real) -> bool {
    x.wf() && y.wf() && x.sub(y).abs().le(pt(e))
}

pub open spec fn bounded(x: Cut, e: real) -> bool {
    x.wf() && x.abs().le(pt(e))
}

pub proof fn signs(x: Cut)
    requires
        x.wf(),
    ensures
        x.neg().wf(),
        x.abs().wf(),
        x.abs().nonnegative(),
        x.le(x.abs()),
        x.neg().le(x.abs()),
{
    lemma_point(0real);
    lemma_abs(x);
    lemma_neg(x);
    lemma_order(x, pt(0real));
    lemma_order(x.neg(), pt(0real));
}

pub proof fn flip(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.sub(y).wf(),
        y.sub(x).wf(),
        x.sub(y).neg() == y.sub(x),
        x.sub(y).abs() == y.sub(x).abs(),
{
    lemma_sub(x, y);
    lemma_sub(y, x);
    lemma_neg(y);
    lemma_neg(x);
    lemma_add(x.neg(), y);
    lemma_neg_add(x, y.neg());
    lemma_abs(x.sub(y));
}

pub proof fn endpoints(x: Cut, y: Cut, e: real)
    requires
        x.wf(),
        y.wf(),
    ensures
        near(x, y, e) == (x.le(y.add(pt(e))) && y.le(x.add(pt(e)))),
        near(x, y, e) == near(y, x, e),
{
    flip(x, y);
    signs(x.sub(y));
    lemma_point(e);
    lemma_add(y, pt(e));
    lemma_add(x, pt(e));
    lemma_add_order(x.sub(y), pt(e), y);
    lemma_add_order(y.sub(x), pt(e), x);
    lemma_sub(x, y);
    lemma_sub(y, x);
}

pub proof fn native(a: real, b: real, e: real)
    ensures
        pt(a).wf(),
        pt(b).wf(),
        pt(e).wf(),
        pt(a).sub(pt(b)) == pt(a - b),
        near(pt(a), pt(b), e) == (abs(a - b) <= e),
        bounded(pt(a), e) == (abs(a) <= e),
{
    lemma_point(a);
    lemma_point(b);
    lemma_point(e);
    lemma_add_points(b, 0real);
    lemma_add_points(a, -b);
    lemma_abs_point(a - b);
    lemma_abs_point(a);
    lemma_point_order(abs(a - b), e);
    lemma_point_order(abs(a), e);
}

pub proof fn enlarge(x: Cut, y: Cut, a: real, b: real)
    requires
        near(x, y, a),
        a <= b,
    ensures
        near(x, y, b),
{
    lemma_point_order(a, b);
}

pub proof fn exact_value(x: Cut)
    requires
        x.wf(),
    ensures
        near(x, x, 0real),
        x.sub(x) == pt(0real),
{
    lemma_neg(x);
    lemma_abs_point(0real);
}

pub proof fn plus_bound(x: Cut, y: Cut, a: real, b: real)
    requires
        bounded(x, a),
        bounded(y, b),
    ensures
        bounded(x.add(y), a + b),
{
    signs(x);
    signs(y);
    lemma_point(a);
    lemma_point(b);
    lemma_add_points(a, b);
    lemma_add(x, y);
    lemma_neg_add(x, y);
    lemma_abs(x.add(y));
    let l = if x.add(y).nonnegative() {
        x
    } else {
        x.neg()
    };
    let r = if x.add(y).nonnegative() {
        y
    } else {
        y.neg()
    };
    lemma_add_order(l, pt(a), r);
    lemma_add(pt(a), r);
    lemma_add_order(r, pt(b), pt(a));
    lemma_add(pt(a), pt(b));
}

proof fn interchange(x: Cut, y: Cut, z: Cut, w: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
        w.wf(),
    ensures
        x.add(y).add(z.add(w)) == x.add(z).add(y.add(w)),
{
    lemma_add(x, y);
    lemma_add(x, z);
    lemma_add_assoc(x, y, z);
    lemma_add_assoc(x, z, y);
    lemma_add(y, z);
    lemma_add_assoc(x.add(y), z, w);
    lemma_add_assoc(x.add(z), y, w);
}

pub proof fn plus(x: Cut, y: Cut, u: Cut, v: Cut, a: real, b: real)
    requires
        near(x, y, a),
        near(u, v, b),
    ensures
        near(x.add(u), y.add(v), a + b),
{
    lemma_sub(x, y);
    lemma_sub(u, v);
    plus_bound(x.sub(y), u.sub(v), a, b);
    lemma_add(x, u);
    lemma_add(y, v);
    lemma_neg_add(y, v);
    lemma_neg(y);
    lemma_neg(v);
    interchange(x, y.neg(), u, v.neg());
}

pub proof fn minus(x: Cut, y: Cut, u: Cut, v: Cut, a: real, b: real)
    requires
        near(x, y, a),
        near(u, v, b),
    ensures
        near(x.sub(u), y.sub(v), a + b),
{
    flip(u, v);
    lemma_neg(v);
    lemma_neg(u);
    lemma_add(u.neg(), v);
    plus(x, y, u.neg(), v.neg(), a, b);
}

pub proof fn chain(x: Cut, y: Cut, z: Cut, a: real, b: real)
    requires
        near(x, y, a),
        near(y, z, b),
    ensures
        near(x, z, a + b),
{
    lemma_sub(x, y);
    lemma_sub(y, z);
    plus_bound(x.sub(y), y.sub(z), a, b);
    lemma_neg(z);
    lemma_add_assoc(x.sub(y), y, z.neg());
}

pub proof fn zero(x: Cut, a: real)
    requires
        x.wf(),
    ensures
        near(x, pt(0real), a) == bounded(x, a),
{
    lemma_point(0real);
    lemma_add_points(0real, 0real);
    lemma_add_zero(x);
}

} // verus!
