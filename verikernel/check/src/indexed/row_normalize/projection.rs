//! Interpret multiplication by the inverse root through both possible
//! reference representations. The propagated magnitude includes the
//! absolute values of both residual operands, even on cancellation.
use super::completed::*;
use super::root::*;
use super::*;
use quantity::Quantity;
use verimath_check::model_proofs::analysis::{
    addition::*, cut::*, limits::*, positive::*, quotient::*, ring::*, root::*,
};
use verimath_check::model_proofs::opspec::quantity::*;

verus! {

impl Row {
    pub open spec fn factor(self, j: int) -> Number {
        self.input(j).times(exact(self.gain(j)))
    }

    pub open spec fn projection(self, j: int) -> Quantity {
        scaled(Quantity::exact(inverse(self.mean())), self.factor(j))
    }

    pub open spec fn ideal(self, j: int) -> Cut {
        self.projection(j).x
    }
}

pub proof fn associate(x: Cut, a: real, b: real)
    requires
        x.wf(),
    ensures
        Cut::point(a).mul(x).mul(Cut::point(b)) == x.mul(Cut::point(a * b)),
        x.mul(Cut::point(a)).mul(Cut::point(b)) == x.mul(Cut::point(a * b)),
{
    hide(Cut::wf);
    lemma_point(a);
    lemma_point(b);
    lemma_mul(x, Cut::point(a));
    lemma_mul_assoc(x, Cut::point(a), Cut::point(b));
    lemma_mul_points(a, b);
}

pub proof fn apply(r: Row, j: int)
    requires
        r.valid(),
        0 <= j < r.width(),
    ensures
        ({
            let a = r.input(j);
            let g = r.gain(j);
            let y = inverse(r.mean());
            let m = Quantity::exact(y).value();
            &&& value_mul(value_mul(Value::Real(a), m), Value::Real(exact(g))) == r.projection(
                j,
            ).value()
            &&& Cut::point(a.x).mul(y).mul(Cut::point(g)) == r.ideal(j)
        }),
{
    hide(Cut::wf);
    hide(inverse);
    row::range(r, j);
    row::total(r);
    identity(r.mean());
    let y = inverse(r.mean());
    let q = Quantity::exact(y);
    let a = r.input(j);
    let g = r.gain(j);
    lemma_abs(y);
    times(q, a);
    lemma_point(a.x);
    lemma_point(a.mag);
    lemma_mul(y, Cut::point(a.x));
    lemma_mul(y.abs(), Cut::point(a.mag));
    times(scaled(q, a), exact(g));
    associate(y, a.x, g);
    associate(y.abs(), a.mag, abs(g));
}

pub proof fn valid(r: Row, j: int)
    requires
        r.valid(),
        0 <= j < r.width(),
    ensures
        r.projection(j).valid(),
        -2real <= r.factor(j).x <= 2real,
{
    hide(Cut::wf);
    hide(inverse);
    hide(Cut::le);
    row::range(r, j);
    row::total(r);
    identity(r.mean());
    let y = inverse(r.mean());
    let a = r.input(j);
    let g = r.gain(j);
    let f = r.factor(j);
    budget::product(a.x, g);
    assert(-2real <= a.x * g <= 2real && abs(a.x) * abs(g) <= a.mag * abs(g)) by (nonlinear_arith)
        requires
            -2real <= a.x <= 2real,
            -1real <= g <= 1real,
            abs(a.x) <= a.mag,
            0real <= abs(g),
    ;
    assert(abs(f.x) <= f.mag);
    interval::multiple(y, f.x);
    lemma_point(f.x);
    lemma_point(abs(f.x));
    lemma_point(f.mag);
    lemma_mul(y, Cut::point(f.x));
    lemma_mul(y, Cut::point(abs(f.x)));
    lemma_mul(y, Cut::point(f.mag));
    lemma_point_order(abs(f.x), f.mag);
    lemma_mul_order(Cut::point(abs(f.x)), Cut::point(f.mag), y);
}

} // verus!
