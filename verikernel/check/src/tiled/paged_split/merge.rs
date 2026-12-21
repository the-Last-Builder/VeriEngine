//! Stable log-sum-exp recombination of two numerator/mass pairs.
use super::distance::*;
use super::estimate::*;
use super::ratio::*;
use verimath_check::model_proofs::analysis::weighted::*;
use vstd::prelude::*;

verus! {

pub ghost struct Partial {
    pub peak: Cut,
    pub sum: Totals,
}

pub ghost struct Pair {
    pub a: Partial,
    pub b: Partial,
}

impl Partial {
    pub open spec fn legal(self) -> bool {
        &&& bounded(self.peak, 16real)
        &&& bounded(self.sum.numerator, 2304real)
        &&& bounded(self.sum.mass, 2304real) && pt(240real).le(self.sum.mass)
    }

    pub open spec fn weight(self, m: Cut) -> Cut {
        self.peak.sub(m).exp()
    }

    pub open spec fn raised(self, m: Cut) -> Totals {
        self.sum.scale(self.weight(m))
    }

    pub open spec fn tracks(self, ideal: Partial) -> bool {
        near(self.peak, ideal.peak, 1real / 4096real) && close(self.sum, ideal.sum, 4real)
    }
}

impl Pair {
    pub open spec fn legal(self) -> bool {
        self.a.legal() && self.b.legal()
    }

    pub open spec fn top(self) -> Cut {
        greater(self.a.peak, self.b.peak)
    }

    pub open spec fn total(self) -> Totals {
        self.a.raised(self.top()).add(self.b.raised(self.top()))
    }

    pub open spec fn out(self) -> Cut {
        normalized(self.total())
    }
}

proof fn raised_bounds(a: Partial, m: Cut)
    requires
        a.legal(),
        m.wf(),
        a.peak.le(m),
    ensures
        a.raised(m).wf(),
        bounded(a.raised(m).mass, 2304real),
        bounded(a.raised(m).numerator, 2304real),
        a.peak == m ==> a.raised(m).mass == a.sum.mass,
{
    scaled_exp(a.peak, m);
    let w = a.weight(m);
    product_bound(w, a.sum.mass, 1real, 2304real);
    product_bound(w, a.sum.numerator, 1real, 2304real);
    positive(a.sum.mass, 240real);
    lemma_mul(w, a.sum.mass);
    lemma_mul_one(a.sum.mass);
}

pub proof fn stable(p: Pair)
    requires
        p.legal(),
    ensures
        p.top().wf(),
        p.a.peak.le(p.top()),
        p.b.peak.le(p.top()),
        p.total().wf(),
        bounded(p.total().numerator, 4608real),
        bounded(p.total().mass, 4608real),
        pt(240real).le(p.total().mass),
        p.total().mass.above(0real),
        bounded(p.out(), 21real),
{
    let m = p.top();
    maximum(p.a.peak, p.b.peak);
    raised_bounds(p.a, m);
    raised_bounds(p.b, m);
    let x = p.a.raised(m);
    let y = p.b.raised(m);
    plus_bound(x.mass, y.mass, 2304real, 2304real);
    plus_bound(x.numerator, y.numerator, 2304real, 2304real);
    lemma_point(0real);
    lemma_add_zero(x.mass);
    lemma_add_zero(y.mass);
    lemma_add(pt(0real), x.mass);
    lemma_add(pt(0real), y.mass);
    lemma_add(x.mass, y.mass);
    lemma_add_order(pt(0real), x.mass, y.mass);
    lemma_add_order(pt(0real), y.mass, x.mass);
    assert(pt(240real).le(p.total().mass));
    ratio_limit(p.total(), 4608real, 240real, 21real);
    positive(p.total().mass, 240real);
}

/// Independence from the two cut shifts and the final common shift.
pub proof fn reunite(xs: Samples, end: int, p: Pair)
    requires
        xs.wf(),
        2048 < end <= xs.active.len(),
        xs.has_active(0, end),
        p.a.peak.wf(),
        p.b.peak.wf(),
        p.a.sum == xs.fold(0, 2048, p.a.peak),
        p.b.sum == xs.fold(2048, end, p.b.peak),
    ensures
        p.out() == normalized(xs.fold(0, end, pt(0real))),
        p.total() == xs.fold(0, end, p.top()),
{
    maximum(p.a.peak, p.b.peak);
    lemma_split(xs, 0, 2048, end, p.a.peak, p.b.peak, p.top());
    lemma_normalized(xs, 0, end, p.top());
}

proof fn one_term(x: Cut, a: Cut, y: Cut, b: Cut)
    requires
        bounded(x, 1real),
        near(x, y, 1real / 1024real),
        near(a, b, 4real),
        bounded(b, 2304real),
    ensures
        near(x.mul(a), y.mul(b), 25real / 4real),
{
    scale_error(a, b, 4real, x, 1real);
    scale_error(x, y, 1real / 1024real, b, 2304real);
    chain(x.mul(a), x.mul(b), y.mul(b), 4real, 2304real / 1024real);
}

proof fn weight_error(a: Partial, b: Partial, x: Cut, y: Cut)
    requires
        a.legal(),
        b.legal(),
        a.tracks(b),
        a.peak.le(x),
        near(x, y, 1real / 4096real),
    ensures
        close(a.raised(x), b.raised(y), 25real / 4real),
{
    scaled_exp(a.peak, x);
    exp_error(a.peak, x, b.peak, y);
    one_term(a.weight(x), a.sum.mass, b.weight(y), b.sum.mass);
    one_term(a.weight(x), a.sum.numerator, b.weight(y), b.sum.numerator);
}

/// Intermediate tensors can contain any permitted values, including
/// rounded maxima which reverse the order of the two exact maxima.
pub proof fn stability(x: Pair, p: Pair)
    requires
        x.legal(),
        p.legal(),
        x.a.tracks(p.a),
        x.b.tracks(p.b),
        bounded(p.out(), 1real),
        pt(1280real).le(p.total().mass),
    ensures
        near(x.out(), p.out(), 1real / 32real),
{
    stable(x);
    stable(p);
    max_error(x.a.peak, x.b.peak, p.a.peak, p.b.peak, 1real / 4096real);
    weight_error(x.a, p.a, x.top(), p.top());
    weight_error(x.b, p.b, x.top(), p.top());
    let a = x.a.raised(x.top());
    let b = x.b.raised(x.top());
    let c = p.a.raised(p.top());
    let d = p.b.raised(p.top());
    let e = 25real / 4real;
    plus(a.mass, c.mass, b.mass, d.mass, e, e);
    plus(a.numerator, c.numerator, b.numerator, d.numerator, e, e);
    quotient(x.total());
    exact_value(x.total().numerator);
    // The global shift retains at least half a unit per key. Deduct the
    // mass error of both materialized splits before bounding the quotient.
    let f = 1280real - (e + e);
    endpoints(x.total().mass, p.total().mass, e + e);
    lemma_point(f);
    lemma_point(e + e);
    lemma_add_points(f, e + e);
    lemma_add_order(pt(f), x.total().mass, pt(e + e));
    assert(pt(f).le(x.total().mass));
    let budget = Budget {
        error: e + e,
        ceiling: 1real,
        floor: f,
        residual: 0real,
        tolerance: 1real / 32real,
    };
    perturb(p.total(), x.total(), x.out(), budget);
}

} // verus!
