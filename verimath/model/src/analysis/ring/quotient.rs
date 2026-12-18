//! Signed division reduces to the positive reciprocal of the actual divisor's
//! absolute value. The numerator's error scale uses that same reciprocal.
use super::*;
use crate::analysis::exponential::*;
use crate::opspec::expr::*;
use crate::opspec::value::*;
use crate::opspec::BinaryOp;

verus! {

impl Cut {
    pub open spec fn abs(self) -> Cut {
        if self.nonnegative() {
            self
        } else {
            self.neg()
        }
    }

    /// Meaningful only for well-formed operands and a nonzero divisor.
    #[verifier::opaque]
    pub open spec fn div(self, y: Cut) -> Cut {
        let r = y.abs().reciprocal();
        self.mul(
            if y.nonnegative() {
                r
            } else {
                r.neg()
            },
        )
    }
}

pub proof fn lemma_abs(x: Cut)
    requires
        x.wf(),
    ensures
        x.abs().wf(),
        x.abs().nonnegative(),
        x.neg().abs() == x.abs(),
        x.abs().above(0real) == (x != Cut::point(0real)),
{
    let zero = Cut::point(0real);
    signs(x);
    lemma_point(0real);
    lemma_add_points(0real, 0real);
    if !x.abs().above(0real) {
        assert(x.abs().le(zero));
        lemma_order(x.abs(), zero);
    }
}

pub proof fn lemma_abs_point(a: real)
    ensures
        Cut::point(a).abs() == Cut::point(abs(a)),
{
    lemma_add_points(a, 0real);
    if a < 0real {
        assert(!Cut::point(a).above(a));
    }
}

// Both multiplication orders are needed: recovering the dividend and
// identifying a quotient from a known product.
proof fn div_factor(x: Cut, y: Cut) -> (i: Cut)
    requires
        x.wf(),
        y.wf(),
        y != Cut::point(0real),
    ensures
        i.wf(),
        x.div(y) == x.mul(i),
        y.mul(i) == Cut::point(1real),
        i.mul(y) == Cut::point(1real),
{
    reveal(Cut::div);
    lemma_abs(y);
    let r = y.abs().reciprocal();
    lemma_reciprocal(y.abs());
    lemma_mul(y.abs(), r);
    if y.nonnegative() {
        r
    } else {
        lemma_neg(r);
        lemma_mul_neg(y.abs(), r);
        lemma_neg(y);
        lemma_mul(y, r.neg());
        r.neg()
    }
}

pub proof fn lemma_div(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        y != Cut::point(0real),
    ensures
        x.div(y).wf(),
        x.div(y).mul(y) == x,
{
    let i = div_factor(x, y);
    lemma_mul(x, i);
    lemma_mul_assoc(x, i, y);
    lemma_mul_one(x);
}

proof fn div_product(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        y != Cut::point(0real),
    ensures
        x.mul(y).div(y) == x,
{
    lemma_mul(x, y);
    let i = div_factor(x.mul(y), y);
    lemma_mul_assoc(x, y, i);
    lemma_mul_one(x);
}

pub proof fn lemma_div_points(a: real, b: real)
    requires
        b != 0real,
    ensures
        Cut::point(a).div(Cut::point(b)) == Cut::point(a / b),
{
    lemma_point(b);
    lemma_point(0real);
    if b < 0real {
        assert(!Cut::point(b).above(b));
    } else {
        assert(Cut::point(b).above(0real));
    }
    assert((a / b) * b == a) by (nonlinear_arith)
        requires
            b != 0real,
    ;
    lemma_point(a / b);
    lemma_mul_points(a / b, b);
    div_product(Cut::point(a / b), Cut::point(b));
}

proof fn abs_mul(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.abs().mul(y.abs()) == x.mul(y).abs(),
{
    lemma_abs(x);
    lemma_abs(y);
    lemma_mul(x.abs(), y.abs());
    lemma_mul(x, y);
    lemma_mul_neg(x, y);
    lemma_abs(x.mul(y));
}

pub proof fn lemma_div_bound(x: Cut, y: Cut, m: Cut)
    requires
        x.wf(),
        y.wf(),
        y != Cut::point(0real),
        m.wf(),
        x.abs().le(m),
    ensures
        m.div(y.abs()).wf(),
        x.div(y).abs().le(m.div(y.abs())),
{
    lemma_abs(y);
    lemma_div(x, y);
    lemma_div(m, y.abs());
    lemma_abs(x.div(y));
    abs_mul(x.div(y), y);
    lemma_mul_order(x.div(y).abs(), m.div(y.abs()), y.abs());
}

pub proof fn lemma_div_cancel(x: Cut, y: Cut, s: Cut)
    requires
        x.wf(),
        y.wf(),
        y != Cut::point(0real),
        s.wf(),
        s.above(0real),
    ensures
        y.mul(s) != Cut::point(0real),
        x.mul(s).div(y.mul(s)) == x.div(y),
{
    lemma_mul(y, s);
    if y.mul(s) == Cut::point(0real) {
        lemma_point(0real);
        lemma_mul_zero(s);
        div_product(y, s);
        div_product(Cut::point(0real), s);
    }
    lemma_div(x, y);
    lemma_mul_assoc(x.div(y), y, s);
    div_product(x.div(y), y.mul(s));
}

// Cancellation gives a divisor of -1/4, not its accumulated scale 65/4.
// Dividing by the latter would not even bound the exact quotient.
proof fn cancelled_divisor_control() {
    let a = exact(1real).plus(exact(-4real));
    let b = exact(8real).plus(exact(-8.25real));
    let x = Cut::point(a.x);
    let m = Cut::point(a.mag);
    let y = Cut::point(b.x);
    let q = eval_binary(BinaryOp::Div, Value::Real(a), Value::Real(b));
    assert(a.x / b.x == 12real && a.mag / abs(b.x) == 20real && a.mag / b.mag < 1real)
        by (nonlinear_arith)
        requires
            a.x == -3real,
            a.mag == 5real,
            b.x == -0.25real,
            abs(b.x) == 0.25real,
            b.mag == 16.25real,
    ;
    assert(q == Value::Real(Number { x: 12real, mag: 20real, valid: true }));
    lemma_abs_point(b.x);
    lemma_div_points(a.x, b.x);
    lemma_div_points(a.mag, abs(b.x));
    lemma_div_points(a.mag, b.mag);
    assert(x.div(y) == Cut::point(12real));
    assert(m.div(y.abs()) == Cut::point(20real));
    assert(x.div(y).above(1real));
    assert(!m.div(Cut::point(b.mag)).above(1real));
    assert(!x.div(y).le(m.div(Cut::point(b.mag))));
}

// The weight may be negative and the shift may have either sign.
proof fn shifted_weight_control(w: Cut, u: Cut, v: Cut, shift: Cut)
    requires
        w.wf(),
        u.wf(),
        v.wf(),
        shift.wf(),
    ensures
        w.mul(u.sub(shift).exp()).div(v.sub(shift).exp()) == w.mul(u.exp()).div(v.exp()),
{
    let a = u.sub(shift).exp();
    let b = v.sub(shift).exp();
    lemma_sub(u, shift);
    lemma_sub(v, shift);
    lemma_exp(u.sub(shift));
    lemma_exp(v.sub(shift));
    lemma_exp(shift);
    lemma_exp_sub(u, shift);
    lemma_exp_sub(v, shift);
    lemma_mul(a, shift.exp());
    lemma_mul(b, shift.exp());
    lemma_mul(w, a);
    lemma_mul_assoc(w, a, shift.exp());
    lemma_div_cancel(w.mul(a), b, shift.exp());
}

} // verus!
