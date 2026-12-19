//! Exact masked exponential weights. A block carries both sums, never a
//! quotient: even an empty block can be moved to another shift and added.
use super::*;
use crate::analysis::ring::quotient::*;
use crate::analysis::ring::*;
pub mod range;
pub mod residual;
pub mod updates;

verus! {

pub ghost struct Samples {
    pub scores: Seq<Cut>,
    pub values: Seq<Cut>,
    pub active: Seq<bool>,
}

pub ghost struct Totals {
    pub mass: Cut,
    pub numerator: Cut,
}

impl Totals {
    pub open spec fn zero() -> Self {
        Totals { mass: Cut::point(0real), numerator: Cut::point(0real) }
    }

    pub open spec fn wf(self) -> bool {
        self.mass.wf() && self.mass.nonnegative() && self.numerator.wf()
    }

    pub open spec fn add(self, other: Self) -> Self {
        Totals { mass: self.mass.add(other.mass), numerator: self.numerator.add(other.numerator) }
    }

    pub open spec fn scale(self, factor: Cut) -> Self {
        Totals { mass: factor.mul(self.mass), numerator: factor.mul(self.numerator) }
    }

    pub open spec fn normalized(self) -> Option<Cut> {
        if self.mass.above(0real) {
            Some(self.numerator.div(self.mass))
        } else {
            None
        }
    }
}

impl Samples {
    pub open spec fn wf(self) -> bool {
        &&& self.scores.len() == self.active.len()
        &&& self.values.len() == self.active.len()
        &&& forall|i: int|
            0 <= i < self.active.len() && #[trigger] self.active[i] ==> self.scores[i].wf()
                && self.values[i].wf()
    }

    pub open spec fn has_active(self, lo: int, hi: int) -> bool {
        exists|i: int| lo <= i < hi && self.active[i]
    }

    pub open spec fn term(self, i: int, shift: Cut) -> Totals {
        if self.active[i] {
            let weight = self.scores[i].sub(shift).exp();
            Totals { mass: weight, numerator: weight.mul(self.values[i]) }
        } else {
            Totals::zero()
        }
    }

    /// Prefix ending at `hi`, starting at `lo` (inclusive).
    pub open spec fn fold(self, lo: int, hi: int, shift: Cut) -> Totals
        decreases hi - lo,
    {
        if hi <= lo {
            Totals::zero()
        } else {
            self.fold(lo, hi - 1, shift).add(self.term(hi - 1, shift))
        }
    }
}

pub proof fn lemma_term(xs: Samples, i: int, shift: Cut)
    requires
        xs.wf(),
        0 <= i < xs.active.len(),
        shift.wf(),
    ensures
        xs.term(i, shift).wf(),
        xs.term(i, shift).mass.above(0real) == xs.active[i],
        !xs.active[i] ==> xs.term(i, shift) == Totals::zero(),
        xs.active[i] && shift == Cut::point(0real) ==> xs.term(i, shift) == (Totals {
            mass: xs.scores[i].exp(),
            numerator: xs.scores[i].exp().mul(xs.values[i]),
        }),
{
    lemma_point(0real);
    if xs.active[i] {
        let x = xs.scores[i];
        lemma_sub(x, shift);
        lemma_exp(x.sub(shift));
        lemma_mul(x.sub(shift).exp(), xs.values[i]);
        if shift == Cut::point(0real) {
            lemma_add_points(0real, 0real);
            lemma_add_zero(x);
        }
    }
}

pub proof fn lemma_fold(xs: Samples, lo: int, hi: int, shift: Cut)
    requires
        xs.wf(),
        0 <= lo <= hi <= xs.active.len(),
        shift.wf(),
    ensures
        xs.fold(lo, hi, shift).wf(),
        xs.fold(lo, hi, shift).mass.above(0real) == xs.has_active(lo, hi),
        !xs.has_active(lo, hi) ==> xs.fold(lo, hi, shift) == Totals::zero(),
        !xs.has_active(lo, hi) ==> xs.fold(lo, hi, shift).normalized() == None,
    decreases hi - lo,
{
    let zero = Cut::point(0real);
    lemma_point(0real);
    if lo < hi {
        let i = hi - 1;
        let p = xs.fold(lo, i, shift);
        let t = xs.term(i, shift);
        lemma_fold(xs, lo, i, shift);
        lemma_term(xs, i, shift);
        assert(xs.has_active(lo, hi) == (xs.has_active(lo, i) || xs.active[i])) by {
            if xs.has_active(lo, hi) {
                let j = choose|j: int| lo <= j < hi && xs.active[j];
                if j < i {
                    assert(xs.has_active(lo, i));
                }
            } else if xs.has_active(lo, i) {
                let j = choose|j: int| lo <= j < i && xs.active[j];
                assert(lo <= j < hi && xs.active[j]);
            }
        }
        lemma_add(p.mass, t.mass);
        lemma_add(p.numerator, t.numerator);
        if xs.active[i] {
            lemma_add(zero, t.mass);
            lemma_add_zero(t.mass);
            lemma_add_order(zero, p.mass, t.mass);
            assert(t.mass.le(p.mass.add(t.mass)));
        } else {
            lemma_add_zero(p.mass);
            lemma_add_zero(p.numerator);
        }
    }
}

proof fn shift_term(xs: Samples, i: int, old: Cut, new: Cut)
    requires
        xs.wf(),
        0 <= i < xs.active.len(),
        old.wf(),
        new.wf(),
    ensures
        xs.term(i, old).scale(old.sub(new).exp()) == xs.term(i, new),
{
    let factor = old.sub(new).exp();
    lemma_sub(old, new);
    lemma_exp(old.sub(new));
    if xs.active[i] {
        let x = xs.scores[i];
        let d = x.sub(old);
        lemma_sub(x, old);
        lemma_neg(new);
        lemma_add_assoc(d, old, new.neg());
        assert(d.add(old.sub(new)) == x.sub(new));
        lemma_exp_add(d, old.sub(new));
        lemma_exp(d);
        lemma_mul(d.exp(), factor);
        lemma_mul_assoc(factor, d.exp(), xs.values[i]);
    } else {
        lemma_mul_zero(factor);
    }
}

pub proof fn lemma_shift(xs: Samples, lo: int, hi: int, old: Cut, new: Cut)
    requires
        xs.wf(),
        0 <= lo <= hi <= xs.active.len(),
        old.wf(),
        new.wf(),
    ensures
        xs.fold(lo, hi, old).scale(old.sub(new).exp()) == xs.fold(lo, hi, new),
    decreases hi - lo,
{
    let factor = old.sub(new).exp();
    lemma_sub(old, new);
    lemma_exp(old.sub(new));
    if lo == hi {
        lemma_mul_zero(factor);
    } else {
        let i = hi - 1;
        let p = xs.fold(lo, i, old);
        let t = xs.term(i, old);
        lemma_fold(xs, lo, i, old);
        lemma_term(xs, i, old);
        lemma_shift(xs, lo, i, old, new);
        shift_term(xs, i, old, new);
        lemma_distributive(factor, p.mass, t.mass);
        lemma_distributive(factor, p.numerator, t.numerator);
    }
}

proof fn append(xs: Samples, lo: int, mid: int, hi: int, shift: Cut)
    requires
        xs.wf(),
        0 <= lo <= mid <= hi <= xs.active.len(),
        shift.wf(),
    ensures
        xs.fold(lo, mid, shift).add(xs.fold(mid, hi, shift)) == xs.fold(lo, hi, shift),
    decreases hi - mid,
{
    let left = xs.fold(lo, mid, shift);
    lemma_fold(xs, lo, mid, shift);
    if mid == hi {
        lemma_add_zero(left.mass);
        lemma_add_zero(left.numerator);
    } else {
        let i = hi - 1;
        let right = xs.fold(mid, i, shift);
        let t = xs.term(i, shift);
        append(xs, lo, mid, i, shift);
        lemma_fold(xs, mid, i, shift);
        lemma_term(xs, i, shift);
        lemma_add_assoc(left.mass, right.mass, t.mass);
        lemma_add_assoc(left.numerator, right.numerator, t.numerator);
    }
}

/// No block needs its own active index, and no shift needs to be a maximum.
pub proof fn lemma_split(xs: Samples, lo: int, mid: int, hi: int, a: Cut, b: Cut, new: Cut)
    requires
        xs.wf(),
        0 <= lo <= mid <= hi <= xs.active.len(),
        a.wf(),
        b.wf(),
        new.wf(),
    ensures
        xs.fold(lo, mid, a).scale(a.sub(new).exp()).add(xs.fold(mid, hi, b).scale(b.sub(new).exp()))
            == xs.fold(lo, hi, new),
{
    lemma_shift(xs, lo, mid, a, new);
    lemma_shift(xs, mid, hi, b, new);
    append(xs, lo, mid, hi, new);
}

pub proof fn lemma_normalized(xs: Samples, lo: int, hi: int, shift: Cut)
    requires
        xs.wf(),
        0 <= lo <= hi <= xs.active.len(),
        shift.wf(),
        xs.has_active(lo, hi),
    ensures
        ({
            let p = xs.fold(lo, hi, shift);
            let r = xs.fold(lo, hi, Cut::point(0real));
            &&& p.mass.above(0real) && r.mass.above(0real)
            &&& p.numerator.div(p.mass).wf()
            &&& p.numerator.div(p.mass) == r.numerator.div(r.mass)
            &&& p.normalized() == r.normalized()
            &&& r.normalized() == Some(r.numerator.div(r.mass))
        }),
{
    let zero = Cut::point(0real);
    let p = xs.fold(lo, hi, shift);
    let factor = shift.sub(zero).exp();
    lemma_point(0real);
    lemma_fold(xs, lo, hi, shift);
    lemma_fold(xs, lo, hi, zero);
    lemma_shift(xs, lo, hi, shift, zero);
    lemma_sub(shift, zero);
    lemma_exp(shift.sub(zero));
    lemma_mul(p.mass, factor);
    lemma_mul(p.numerator, factor);
    lemma_div(p.numerator, p.mass);
    lemma_div_cancel(p.numerator, p.mass, factor);
}

// One positive and one negative contribution leave a negative quotient.
// The next contribution cancels it exactly without canceling the mass.
proof fn cancellation_control(masked_score: Cut, masked_value: Cut) {
    let s = Cut::point(-2real);
    let a = Cut::point(1real);
    let b = Cut::point(-3real);
    let zero = Cut::point(0real);
    let xs = Samples {
        scores: seq![s, s, s, masked_score],
        values: seq![Cut::point(3real), Cut::point(-7real), Cut::point(4real), masked_value],
        active: seq![true, true, true, false],
    };
    lemma_point(-2real);
    lemma_point(1real);
    lemma_point(-3real);
    lemma_point(3real);
    lemma_point(-7real);
    lemma_point(4real);
    lemma_point(0real);
    assert forall|i: int|
        0 <= i < xs.active.len() && #[trigger] xs.active[i] implies xs.scores[i].wf()
        && xs.values[i].wf() by {
        assert(i == 0 || i == 1 || i == 2);
    }
    assert(xs.wf());
    lemma_neg(s);
    lemma_exp_zero();
    lemma_mul_one(xs.values[0]);
    lemma_mul_one(xs.values[1]);
    lemma_mul_one(xs.values[2]);
    lemma_add_points(0real, 1real);
    lemma_add_points(0real, 3real);
    lemma_add_points(1real, 1real);
    lemma_add_points(3real, -7real);
    lemma_add_points(2real, 1real);
    lemma_add_points(-4real, 4real);
    assert(xs.fold(0, 0, s) == Totals::zero());
    assert(xs.fold(0, 1, s) == (Totals { mass: a, numerator: Cut::point(3real) }));
    assert(xs.fold(0, 2, s) == (Totals { mass: Cut::point(2real), numerator: Cut::point(-4real) }));
    assert(xs.fold(0, 3, s) == (Totals { mass: Cut::point(3real), numerator: zero }));

    lemma_split(xs, 0, 1, 2, a, b, s);
    lemma_add_points(-2real, 0real);
    lemma_add_points(1real, 2real);
    lemma_add_points(-3real, 2real);
    let pair = xs.fold(0, 1, a).scale(Cut::point(3real).exp()).add(
        xs.fold(1, 2, b).scale(Cut::point(-1real).exp()),
    );
    assert(xs.active[0]);
    lemma_normalized(xs, 0, 2, s);
    lemma_div_points(-4real, 2real);
    assert(pair.normalized() == Some(s));
    assert(xs.fold(0, 2, zero).normalized() == Some(s));

    // The suffix has storage but no defined score or value is required.
    lemma_fold(xs, 3, 4, b);
    assert(!xs.has_active(3, 4));
    assert(xs.fold(3, 4, b).normalized() == None);
    lemma_split(xs, 0, 3, 4, s, b, a);
    lemma_sub(b, a);
    lemma_exp(b.sub(a));
    lemma_mul_zero(b.sub(a).exp());
    lemma_fold(xs, 0, 3, a);
    lemma_shift(xs, 0, 3, s, a);
    let p = xs.fold(0, 3, a);
    lemma_add_zero(p.mass);
    lemma_add_zero(p.numerator);
    assert(xs.fold(0, 4, a) == p);
    lemma_normalized(xs, 0, 3, s);
    lemma_normalized(xs, 0, 3, a);
    lemma_div_points(0real, 3real);
    assert(xs.fold(0, 4, a).normalized() == Some(zero));
}

} // verus!
