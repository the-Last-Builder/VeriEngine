//! Compare both accumulators to the same final reference. A change in mass
//! enters with its sign, including when it cancels a change in numerator.
use super::*;
use crate::analysis::limits::*;
use crate::opspec::value::*;

verus! {

impl Totals {
    pub open spec fn residual(self, y: Cut) -> Cut {
        self.numerator.sub(y.mul(self.mass))
    }
}

proof fn abs_upper(x: Cut)
    requires
        x.wf(),
    ensures
        x.le(x.abs()),
        x.neg().le(x.abs()),
        x.abs().wf(),
{
    let zero = Cut::point(0real);
    lemma_point(0real);
    lemma_abs(x);
    lemma_neg(x);
    lemma_add_zero(x.neg());
    lemma_add(zero, x.neg());
    lemma_sub_order(zero, x);
    lemma_order(x, zero);
    lemma_order(x.neg(), zero);
    if x.nonnegative() {
        lemma_sub_order(zero, x.neg());
        lemma_add_zero(x);
        lemma_add(zero, x);
    }
}

proof fn triangle(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.add(y).abs().le(x.abs().add(y.abs())),
{
    abs_upper(x);
    abs_upper(y);
    lemma_add(x, y);
    let a = if x.add(y).nonnegative() {
        x
    } else {
        x.neg()
    };
    let b = if x.add(y).nonnegative() {
        y
    } else {
        y.neg()
    };
    lemma_neg(x);
    lemma_neg(y);
    lemma_neg_add(x, y);
    lemma_add_order(a, x.abs(), b);
    lemma_add(x.abs(), b);
    lemma_add_order(b, y.abs(), x.abs());
    lemma_add(x.abs(), y.abs());
}

proof fn scale_abs(a: Cut, x: Cut)
    requires
        a.wf(),
        a.nonnegative(),
        x.wf(),
    ensures
        a.mul(x).abs() == a.mul(x.abs()),
{
    lemma_abs(x);
    lemma_mul(a, x.abs());
    lemma_mul(a, x);
    lemma_mul_neg(a, x);
    lemma_abs(a.mul(x));
}

proof fn scale_sub(a: Cut, x: Cut, y: Cut)
    requires
        a.wf(),
        x.wf(),
        y.wf(),
    ensures
        a.mul(x.sub(y)) == a.mul(x).sub(a.mul(y)),
{
    lemma_neg(y);
    lemma_distributive(a, x, y.neg());
    lemma_mul_neg(a, y);
}

/// The final rounding term is measured against the actual pair, not the
/// exact denominator. No hypothesis that q is an exact quotient is needed.
pub proof fn lemma_ratio_bound(y: Cut, p: Cut, d: Cut, q: Cut, tolerance: Cut)
    requires
        y.wf(),
        p.wf(),
        d.wf(),
        d.above(0real),
        q.wf(),
        tolerance.wf(),
        p.sub(y.mul(d)).abs().add(q.mul(d).sub(p).abs()).le(tolerance.mul(d)),
    ensures
        q.sub(y).abs().le(tolerance),
{
    let r = p.sub(y.mul(d));
    let e = q.mul(d).sub(p);
    lemma_mul(y, d);
    lemma_mul(q, d);
    lemma_sub(p, y.mul(d));
    lemma_sub(q.mul(d), p);
    lemma_neg(y.mul(d));
    lemma_add_assoc(e, p, y.mul(d).neg());
    lemma_add(r, e);
    lemma_sub(q, y);
    scale_sub(d, q, y);
    assert(r.add(e) == d.mul(q.sub(y)));
    triangle(r, e);
    assert(d.nonnegative());
    scale_abs(d, q.sub(y));
    lemma_abs(q.sub(y));
    lemma_mul(d, q.sub(y).abs());
    lemma_mul_order(q.sub(y).abs(), tolerance, d);
}

proof fn point_sub(a: real, b: real)
    ensures
        Cut::point(a).sub(Cut::point(b)) == Cut::point(a - b),
{
    lemma_add_points(b, 0real);
    lemma_add_points(a, -b);
}

/// Only the physical observations are native. In particular the reference
/// and the tolerance computed from its scale may be non-point cuts.
pub proof fn lemma_decoded_bound(y: Cut, p: real, d: real, q: real, tolerance: Cut)
    requires
        y.wf(),
        d > 0real,
        tolerance.wf(),
        Cut::point(p).sub(y.mul(Cut::point(d))).abs().add(Cut::point(abs(q * d - p))).le(
            tolerance.mul(Cut::point(d)),
        ),
    ensures
        Cut::point(q).sub(y).abs().le(tolerance),
{
    lemma_point(p);
    lemma_point(d);
    lemma_point(q);
    lemma_mul_points(q, d);
    point_sub(q * d, p);
    lemma_abs_point(q * d - p);
    lemma_ratio_bound(y, Cut::point(p), Cut::point(d), Cut::point(q), tolerance);
}

/// When the reference itself is native, conclude the native policy inequality.
pub proof fn lemma_native_bound(y: real, p: real, d: real, q: real, tolerance: real)
    requires
        d > 0real,
        abs(p - y * d) + abs(q * d - p) <= tolerance * d,
    ensures
        abs(q - y) <= tolerance,
{
    lemma_point(y);
    lemma_point(tolerance);
    lemma_mul_points(y, d);
    point_sub(p, y * d);
    lemma_abs_point(p - y * d);
    lemma_add_points(abs(p - y * d), abs(q * d - p));
    lemma_mul_points(tolerance, d);
    lemma_point_order(abs(p - y * d) + abs(q * d - p), tolerance * d);
    lemma_decoded_bound(Cut::point(y), p, d, q, Cut::point(tolerance));
    point_sub(q, y);
    lemma_abs_point(q - y);
    lemma_point_order(abs(q - y), tolerance);
}

pub proof fn lemma_normalized_bound(
    xs: Samples,
    lo: int,
    hi: int,
    p: real,
    d: real,
    q: real,
    tolerance: Cut,
)
    requires
        xs.wf(),
        0 <= lo <= hi <= xs.active.len(),
        xs.has_active(lo, hi),
        d > 0real,
        tolerance.wf(),
        ({
            let exact = xs.fold(lo, hi, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            Cut::point(p).sub(y.mul(Cut::point(d))).abs().add(Cut::point(abs(q * d - p))).le(
                tolerance.mul(Cut::point(d)),
            )
        }),
    ensures
        ({
            let exact = xs.fold(lo, hi, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            &&& exact.normalized() == Some(y)
            &&& y.wf()
            &&& Cut::point(q).sub(y).abs().le(tolerance)
        }),
{
    let zero = Cut::point(0real);
    let exact = xs.fold(lo, hi, zero);
    lemma_point(0real);
    lemma_normalized(xs, lo, hi, zero);
    lemma_decoded_bound(exact.numerator.div(exact.mass), p, d, q, tolerance);
}

// Algebra also applies to signed errors, whose mass field need not be positive.
proof fn residual_add(y: Cut, x: Totals, z: Totals)
    requires
        y.wf(),
        x.numerator.wf(),
        x.mass.wf(),
        z.numerator.wf(),
        z.mass.wf(),
    ensures
        x.add(z).residual(y) == x.residual(y).add(z.residual(y)),
        x.add(z).mass.wf(),
        x.add(z).numerator.wf(),
{
    let p = x.numerator;
    let q = z.numerator;
    let a = y.mul(x.mass).neg();
    let b = y.mul(z.mass).neg();
    lemma_add(x.mass, z.mass);
    lemma_add(p, q);
    lemma_mul(y, x.mass);
    lemma_mul(y, z.mass);
    lemma_distributive(y, x.mass, z.mass);
    lemma_neg_add(y.mul(x.mass), y.mul(z.mass));
    lemma_neg(y.mul(x.mass));
    lemma_neg(y.mul(z.mass));
    lemma_add_assoc(p.add(q), a, b);
    lemma_add_assoc(p, q, a);
    lemma_add(q, a);
    lemma_add_assoc(p, a, q);
    lemma_add(p, a);
    lemma_add_assoc(p.add(a), q, b);
}

proof fn residual_scale(y: Cut, x: Totals, a: Cut)
    requires
        y.wf(),
        x.wf(),
        a.wf(),
        a.nonnegative(),
    ensures
        x.scale(a).wf(),
        x.residual(y).wf(),
        x.scale(a).residual(y).wf(),
        x.scale(a).residual(y) == a.mul(x.residual(y)),
        x.scale(a).residual(y).abs() == a.mul(x.residual(y).abs()),
{
    lemma_mul(y, x.mass);
    lemma_sub(x.numerator, y.mul(x.mass));
    lemma_mul(a, x.mass);
    lemma_mul(a, x.numerator);
    lemma_mul(a, y);
    lemma_mul_assoc(y, a, x.mass);
    lemma_mul_assoc(a, y, x.mass);
    scale_sub(a, x.numerator, y.mul(x.mass));
    lemma_mul(a, x.residual(y));
    scale_abs(a, x.residual(y));
}

/// Merge two blocks at independent nonnegative scales. dp and dd are the
/// signed deviations of the new pair from those common-scale sums.
pub proof fn lemma_residual_merge(
    y: Cut,
    left: Totals,
    a: Cut,
    right: Totals,
    b: Cut,
    dp: Cut,
    dd: Cut,
)
    requires
        y.wf(),
        left.wf(),
        right.wf(),
        a.wf(),
        a.nonnegative(),
        b.wf(),
        b.nonnegative(),
        dp.wf(),
        dd.wf(),
    ensures
        ({
            let t = left.scale(a).add(right.scale(b));
            let r = t.numerator.add(dp).sub(y.mul(t.mass.add(dd)));
            let err = dp.sub(y.mul(dd));
            &&& r.wf()
            &&& r == a.mul(left.residual(y)).add(b.mul(right.residual(y))).add(err)
            &&& r.abs().le(
                a.mul(left.residual(y).abs()).add(b.mul(right.residual(y).abs())).add(err.abs()),
            )
        }),
{
    residual_scale(y, left, a);
    residual_scale(y, right, b);
    let x = left.scale(a);
    let z = right.scale(b);
    let e = Totals { numerator: dp, mass: dd };
    residual_add(y, x, z);
    residual_add(y, x.add(z), e);
    let l = x.residual(y);
    let r = z.residual(y);
    let err = e.residual(y);
    lemma_mul(y, dd);
    lemma_sub(dp, y.mul(dd));
    lemma_add(l, r);
    lemma_add(l.add(r), err);
    triangle(l.add(r), err);
    triangle(l, r);
    lemma_abs(l);
    lemma_abs(r);
    lemma_abs(l.add(r));
    lemma_abs(err);
    lemma_add(l.abs(), r.abs());
    lemma_add_order(l.add(r).abs(), l.abs().add(r.abs()), err.abs());
}

/// One contribution uses the very same w for the numerator and mass.
pub proof fn lemma_residual_step(y: Cut, prior: Totals, a: Cut, w: Cut, v: Cut, dp: Cut, dd: Cut)
    requires
        y.wf(),
        prior.wf(),
        a.wf(),
        a.nonnegative(),
        w.wf(),
        w.nonnegative(),
        v.wf(),
        dp.wf(),
        dd.wf(),
    ensures
        ({
            let p = a.mul(prior.numerator).add(w.mul(v)).add(dp);
            let d = a.mul(prior.mass).add(w).add(dd);
            let err = dp.sub(y.mul(dd));
            &&& p.sub(y.mul(d)).wf()
            &&& p.sub(y.mul(d)) == a.mul(prior.residual(y)).add(w.mul(v.sub(y))).add(err)
            &&& p.sub(y.mul(d)).abs().le(
                a.mul(prior.residual(y).abs()).add(w.mul(v.sub(y).abs())).add(err.abs()),
            )
        }),
{
    lemma_point(1real);
    lemma_mul_one(y);
    lemma_mul_one(w);
    lemma_residual_merge(y, prior, a, Totals { numerator: v, mass: Cut::point(1real) }, w, dp, dd);
}

/// The two exact block residuals cancel at the unshifted reference, even
/// when a block is empty and has no normalized value of its own.
pub proof fn lemma_split_residual(
    xs: Samples,
    lo: int,
    mid: int,
    hi: int,
    a: Cut,
    b: Cut,
    shift: Cut,
)
    requires
        xs.wf(),
        0 <= lo <= mid <= hi <= xs.active.len(),
        xs.has_active(lo, hi),
        a.wf(),
        b.wf(),
        shift.wf(),
    ensures
        ({
            let zero = Cut::point(0real);
            let exact = xs.fold(lo, hi, zero);
            let y = exact.numerator.div(exact.mass);
            let left = xs.fold(lo, mid, a);
            let right = xs.fold(mid, hi, b);
            &&& exact.normalized() == Some(y)
            &&& y.wf()
            &&& xs.fold(lo, hi, shift).residual(y) == zero
            &&& a.sub(shift).exp().mul(left.residual(y)).add(
                b.sub(shift).exp().mul(right.residual(y)),
            ) == zero
        }),
{
    let t = xs.fold(lo, hi, shift);
    let y = t.numerator.div(t.mass);
    lemma_point(0real);
    lemma_fold(xs, lo, hi, shift);
    lemma_normalized(xs, lo, hi, shift);
    lemma_div(t.numerator, t.mass);
    lemma_neg(t.numerator);
    assert(t.residual(y) == Cut::point(0real));
    lemma_split(xs, lo, mid, hi, a, b, shift);
    lemma_fold(xs, lo, mid, a);
    lemma_fold(xs, mid, hi, b);
    lemma_sub(a, shift);
    lemma_sub(b, shift);
    lemma_exp(a.sub(shift));
    lemma_exp(b.sub(shift));
    let left = xs.fold(lo, mid, a);
    let right = xs.fold(mid, hi, b);
    let u = a.sub(shift).exp();
    let v = b.sub(shift).exp();
    residual_scale(y, left, u);
    residual_scale(y, right, v);
    residual_add(y, left.scale(u), right.scale(v));
}

// A denominator perturbation and a nonzero final rounding residual both
// matter, even though the numerator itself is unchanged.
proof fn denominator_control() {
    let y = 0.5real;
    let p = 1real;
    let d = 2.125real;
    let q = 0.46875real;
    assert(p - y * d == -0.0625real);
    assert(q * d - p == -0.00390625real);
    assert(abs(p - y * d) + abs(q * d - p) == 0.03125real * d);
    lemma_native_bound(y, p, d, q, 0.03125real);
    assert(abs(q - y) == 0.03125real);
}

// Opposite signed block residuals cancel. A proportional pair of nonzero
// roundoff errors preserves that cancellation even at zero tolerance.
proof fn proportional_control() {
    let y = Cut::point(0.5real);
    let prior = Totals { numerator: Cut::point(2real), mass: Cut::point(2real) };
    let a = Cut::point(0.5real);
    let w = Cut::point(1real);
    let v = Cut::point(0real);
    let dp = Cut::point(-0.125real);
    let dd = Cut::point(-0.25real);
    lemma_point(0.5real);
    lemma_point(2real);
    lemma_point(1real);
    lemma_point(0real);
    lemma_point(-0.125real);
    lemma_point(-0.25real);
    lemma_residual_step(y, prior, a, w, v, dp, dd);
    lemma_mul_points(0.5real, 2real);
    point_sub(2real, 1real);
    lemma_mul_points(0.5real, 1real);
    point_sub(0real, 0.5real);
    lemma_sub(v, y);
    lemma_mul_one(v.sub(y));
    lemma_add_points(0.5real, -0.5real);
    lemma_mul_points(0.5real, -0.25real);
    lemma_neg(dp);
    lemma_add_zero(v);
    assert(dp.sub(y.mul(dd)) == v);
    lemma_mul_zero(w);
    lemma_add_zero(w);
    lemma_add_points(1real, 1real);
    lemma_add_points(1real, -0.125real);
    lemma_add_points(2real, -0.25real);
    let t = Totals { numerator: Cut::point(0.875real), mass: Cut::point(1.75real) };
    assert(t.residual(y) == v);
    lemma_native_bound(0.5real, 0.875real, 1.75real, 0.5real, 0real);
}

// Sixty-three masked zeros leave the numerator unchanged. Counting them
// in the mass makes the exact physical quotient violate the output budget.
proof fn masked_leak_control() {
    let zero = Cut::point(0real);
    let half = Cut::point(0.5real);
    let xs = Samples {
        scores: Seq::new(64, |_: int| zero),
        values: Seq::new(
            64,
            |i: int|
                if i == 0 {
                    half
                } else {
                    zero
                },
        ),
        active: Seq::new(64, |i: int| i == 0),
    };
    lemma_point(0real);
    lemma_point(0.5real);
    assert(xs.wf());
    assert(xs.active[0]);
    assert(!xs.has_active(1, 64));
    lemma_fold(xs, 1, 64, zero);
    lemma_term(xs, 0, zero);
    lemma_exp_zero();
    lemma_mul_one(half);
    lemma_add_points(0real, 1real);
    lemma_add_points(0real, 0.5real);
    assert(xs.fold(0, 0, zero) == Totals::zero());
    assert(xs.fold(0, 1, zero) == (Totals { numerator: half, mass: Cut::point(1real) }));
    lemma_split_residual(xs, 0, 1, 64, zero, zero, zero);
    lemma_split(xs, 0, 1, 64, zero, zero, zero);
    lemma_neg(zero);
    lemma_point(1real);
    lemma_mul_one(zero);
    lemma_mul_one(Cut::point(1real));
    lemma_add_zero(half);
    lemma_add_zero(Cut::point(1real));
    let exact = xs.fold(0, 64, zero);
    assert(exact.mass == Cut::point(1real));
    lemma_div_points(0.5real, 1real);
    assert(exact.normalized() == Some(half));
    let p = 0.5real;
    let d = 64real;
    let q = 1real / 128real;
    let tolerance = 1real / 20real;
    assert(q * d == p);
    assert(abs(p - 0.5real * d) + abs(q * d - p) > tolerance * d);
    assert(abs(q - 0.5real) > tolerance);
    lemma_point(tolerance);
    point_sub(q, 0.5real);
    lemma_abs_point(q - 0.5real);
    lemma_point_order(abs(q - 0.5real), tolerance);
    assert(!Cut::point(p).sub(half.mul(Cut::point(d))).abs().add(Cut::point(abs(q * d - p))).le(
        Cut::point(tolerance).mul(Cut::point(d)),
    )) by {
        if Cut::point(p).sub(half.mul(Cut::point(d))).abs().add(Cut::point(abs(q * d - p))).le(
            Cut::point(tolerance).mul(Cut::point(d)),
        ) {
            lemma_normalized_bound(xs, 0, 64, p, d, q, Cut::point(tolerance));
        }
    }
}

} // verus!
