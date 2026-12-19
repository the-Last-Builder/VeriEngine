//! Conditional numerical pairing, not a proof of which keys were loaded or
//! executed. Equal decoded values cannot distinguish different source keys.
use super::*;
use verimath_model::analysis::exponential::weighted as sums;

mod controls;
pub mod operand;
pub mod output;
pub mod precision;
pub mod row;

verus! {

/// Include masked slots. The FMA is strict even there, and no nonzero
/// physical weight may enter the mass through a masked slot. `allowed`
/// ties the FMA input and the uncast addition to this very same weight word.
pub open spec fn ordered(
    arch: TargetArch,
    steps: Seq<Step>,
    xs: Samples,
    lo: int,
    hi: int,
) -> bool {
    &&& xs.wf()
    &&& 0 <= lo <= hi <= xs.active.len()
    &&& steps.len() == hi - lo
    &&& admissible(arch, steps)
    &&& forall|i: int|
        0 <= i < steps.len() ==> {
            let s = #[trigger] steps[i];
            &&& Cut::point(Storage::F32.decode(s.value)) == xs.values[lo + i]
            &&& !xs.active[lo + i] ==> Storage::F32.decode(s.weight) == 0real
        }
}

/// The same shift throughout, not a separate normalization per key.
pub open spec fn mismatch(s: Step, xs: Samples, key: int, shift: Cut, y: Cut) -> Cut {
    let w = Cut::point(Storage::F32.decode(s.weight));
    w.sub(xs.term(key, shift).mass).mul(xs.values[key].sub(y))
}

pub open spec fn deviation(
    steps: Seq<Step>,
    xs: Samples,
    lo: int,
    end: int,
    shift: Cut,
    y: Cut,
) -> Cut
    decreases end,
{
    if end <= 0 {
        Cut::point(0real)
    } else {
        let i = end - 1;
        deviation(steps, xs, lo, i, shift, y).add(mismatch(steps[i], xs, lo + i, shift, y)).add(
            steps[i].error(at(steps, i), y),
        )
    }
}

/// A sufficient bound even without cancellation between terms or steps.
pub open spec fn charges(
    steps: Seq<Step>,
    xs: Samples,
    lo: int,
    end: int,
    shift: Cut,
    y: Cut,
) -> Cut
    decreases end,
{
    if end <= 0 {
        Cut::point(0real)
    } else {
        let i = end - 1;
        charges(steps, xs, lo, i, shift, y).add(mismatch(steps[i], xs, lo + i, shift, y).abs()).add(
            steps[i].error(at(steps, i), y).abs(),
        )
    }
}

proof fn upper(x: Cut)
    requires
        x.wf(),
    ensures
        x.le(x.abs()),
        x.neg().le(x.abs()),
        x.abs().wf(),
        x.neg().wf(),
{
    let z = Cut::point(0real);
    lemma_point(0real);
    lemma_abs(x);
    lemma_neg(x);
    lemma_order(x, z);
    lemma_order(x.neg(), z);
    lemma_sub_order(z, x);
    lemma_add(z, x.neg());
    lemma_add_zero(x.neg());
    lemma_sub_order(z, x.neg());
    lemma_add(z, x);
    lemma_add_zero(x);
}

proof fn charge(x: Cut, bound: Cut, t: Cut)
    requires
        x.wf(),
        bound.wf(),
        x.abs().le(bound),
        t.wf(),
    ensures
        x.add(t).wf(),
        bound.add(t.abs()).wf(),
        x.add(t).abs().le(bound.add(t.abs())),
{
    upper(x);
    upper(t);
    lemma_add(x, t);
    lemma_neg_add(x, t);
    let a = if x.add(t).nonnegative() {
        x
    } else {
        x.neg()
    };
    let b = if x.add(t).nonnegative() {
        t
    } else {
        t.neg()
    };
    lemma_add_order(a, bound, b);
    lemma_add(bound, b);
    lemma_add_order(b, t.abs(), bound);
    lemma_add(bound, t.abs());
}

// Move the exact centered contribution next to the exact prefix.
proof fn regroup(r: Cut, d: Cut, a: Cut, b: Cut, e: Cut)
    requires
        r.wf(),
        d.wf(),
        a.wf(),
        b.wf(),
        e.wf(),
    ensures
        r.add(d).add(a.add(b)).add(e) == r.add(a).add(d.add(b).add(e)),
{
    lemma_add(r, d);
    lemma_add(r, a);
    lemma_add(d, a);
    lemma_add(d, b);
    lemma_add_assoc(r.add(d), a, b);
    lemma_add_assoc(r, d, a);
    lemma_add_assoc(r, a, d);
    lemma_add_assoc(r.add(a), d, b);
    lemma_add_assoc(r.add(a), d.add(b), e);
}

proof fn ideal_step(p: Totals, w: Cut, v: Cut, y: Cut)
    requires
        p.wf(),
        w.wf(),
        w.nonnegative(),
        v.wf(),
        y.wf(),
    ensures
        ({
            let next = p.add(Totals { mass: w, numerator: w.mul(v) });
            &&& next.residual(y).wf()
            &&& next.residual(y) == p.residual(y).add(w.mul(v.sub(y)))
        }),
{
    let z = Cut::point(0real);
    lemma_point(0real);
    lemma_point(1real);
    lemma_point_order(0real, 1real);
    lemma_residual_step(y, p, Cut::point(1real), w, v, z, z);
    lemma_mul_one(p.mass);
    lemma_mul_one(p.numerator);
    lemma_mul(w, v);
    lemma_add(p.mass, w);
    lemma_add(p.numerator, w.mul(v));
    lemma_add_zero(p.mass.add(w));
    lemma_add_zero(p.numerator.add(w.mul(v)));
    lemma_mul_zero(y);
    lemma_add_points(0real, 0real);
    lemma_mul(y, p.mass);
    lemma_sub(p.numerator, y.mul(p.mass));
    lemma_mul_one(p.residual(y));
    lemma_sub(v, y);
    lemma_mul(w, v.sub(y));
    lemma_add(p.residual(y), w.mul(v.sub(y)));
    lemma_add_zero(p.residual(y).add(w.mul(v.sub(y))));
}

proof fn error_wf(arch: TargetArch, s: Step, prior: Pair, y: Cut)
    requires
        s.allowed(arch, prior),
        y.wf(),
    ensures
        s.error(prior, y).wf(),
{
    let t = Storage::F32;
    let w = t.decode(s.weight);
    let v = t.decode(s.value);
    let cast = t.decode(s.wide) - w;
    let fma = t.decode(s.out.numerator) - (t.decode(s.wide) * v + t.decode(prior.numerator));
    let add = t.decode(s.out.mass) - (t.decode(prior.mass) + w);
    lemma_point(cast * v + fma);
    lemma_point(add);
    lemma_mul(y, Cut::point(add));
    lemma_sub(Cut::point(cast * v + fma), y.mul(Cut::point(add)));
}

// No prefix quotient: an initial run of masked keys is allowed.
proof fn prefix(
    arch: TargetArch,
    steps: Seq<Step>,
    xs: Samples,
    lo: int,
    hi: int,
    end: int,
    shift: Cut,
    y: Cut,
)
    requires
        ordered(arch, steps, xs, lo, hi),
        0 <= end <= steps.len(),
        shift.wf(),
        y.wf(),
    ensures
        ({
            let r = xs.fold(lo, lo + end, shift).residual(y);
            let d = deviation(steps, xs, lo, end, shift, y);
            let b = charges(steps, xs, lo, end, shift, y);
            &&& r.wf() && d.wf() && b.wf()
            &&& signed(steps, end, y) == r.add(d)
            &&& d.abs().le(b)
        }),
    decreases end,
{
    if end == 0 {
        lemma_point(0real);
        lemma_mul_zero(y);
        lemma_add_points(0real, 0real);
        lemma_abs_point(0real);
    } else {
        let i = end - 1;
        let k = lo + i;
        let s = steps[i];
        let p = xs.fold(lo, k, shift);
        let w = xs.term(k, shift).mass;
        let u = Cut::point(Storage::F32.decode(s.weight));
        let v = xs.values[k];
        let c = v.sub(y);
        let d = deviation(steps, xs, lo, i, shift, y);
        let b = charges(steps, xs, lo, i, shift, y);
        let m = mismatch(s, xs, k, shift, y);
        let e = s.error(at(steps, i), y);
        prefix(arch, steps, xs, lo, hi, i, shift, y);
        assert(s.allowed(arch, at(steps, i)));
        assert(Storage::F32.finite(s.weight) && Storage::F32.finite(s.value));
        assert(v == Cut::point(Storage::F32.decode(s.value)));
        lemma_point(Storage::F32.decode(s.value));
        lemma_point(Storage::F32.decode(s.weight));
        sums::lemma_fold(xs, lo, k, shift);
        sums::lemma_term(xs, k, shift);
        if !xs.active[k] {
            lemma_mul_zero(v);
        }
        assert(xs.term(k, shift).numerator == w.mul(v));
        ideal_step(p, w, v, y);
        lemma_sub(v, y);
        lemma_sub(u, w);
        lemma_mul(u, c);
        lemma_mul(w, c);
        lemma_mul(u.sub(w), c);
        lemma_distributive(c, u.sub(w), w);
        lemma_add(m, w.mul(c));
        assert(u.mul(c) == w.mul(c).add(m));
        error_wf(arch, s, at(steps, i), y);
        regroup(p.residual(y), d, w.mul(c), m, e);
        charge(d, b, m);
        charge(d.add(m), b.add(m.abs()), e);
    }
}

/// At the independent unshifted quotient the entire shifted ideal residual
/// vanishes, not each centered summand. No physical sum is assumed exact.
pub proof fn lemma_signed(
    arch: TargetArch,
    steps: Seq<Step>,
    xs: Samples,
    lo: int,
    hi: int,
    shift: Cut,
)
    requires
        ordered(arch, steps, xs, lo, hi),
        xs.has_active(lo, hi),
        shift.wf(),
    ensures
        ({
            let exact = xs.fold(lo, hi, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            let n = steps.len() as int;
            let d = deviation(steps, xs, lo, n, shift, y);
            let b = charges(steps, xs, lo, n, shift, y);
            &&& exact.mass.above(0real) && y.wf()
            &&& xs.fold(lo, hi, shift).normalized() == Some(y)
            &&& signed(steps, n, y) == d
            &&& d.wf() && b.wf() && d.abs().le(b)
        }),
{
    let z = Cut::point(0real);
    let exact = xs.fold(lo, hi, z);
    let y = exact.numerator.div(exact.mass);
    lemma_point(0real);
    sums::lemma_normalized(xs, lo, hi, shift);
    lemma_split_residual(xs, lo, lo, hi, shift, shift, shift);
    prefix(arch, steps, xs, lo, hi, steps.len() as int, shift, y);
    let d = deviation(steps, xs, lo, steps.len() as int, shift, y);
    lemma_add(z, d);
    lemma_add_zero(d);
}

/// Pay the local charges and final observed word discrepancy, both in
/// numerator units. The divisor here is the actual rounded mass.
pub open spec fn sufficient(
    steps: Seq<Step>,
    xs: Samples,
    lo: int,
    hi: int,
    shift: Cut,
    q: int,
    tolerance: Cut,
) -> bool {
    let n = steps.len() as int;
    let pair = at(steps, n);
    let t = Storage::F32;
    let d = t.decode(pair.mass);
    let final_error = abs(t.decode(q) * d - t.decode(pair.numerator));
    match xs.fold(lo, hi, Cut::point(0real)).normalized() {
        Some(y) => charges(steps, xs, lo, n, shift, y).add(Cut::point(final_error)).le(
            tolerance.mul(Cut::point(d)),
        ),
        None => false,
    }
}

pub proof fn lemma_budget(
    arch: TargetArch,
    steps: Seq<Step>,
    xs: Samples,
    lo: int,
    hi: int,
    shift: Cut,
    q: int,
    tolerance: Cut,
)
    requires
        ordered(arch, steps, xs, lo, hi),
        xs.has_active(lo, hi),
        shift.wf(),
        has_positive(steps, steps.len() as int),
        Storage::F32.finite(q),
        tolerance.wf(),
        sufficient(steps, xs, lo, hi, shift, q, tolerance),
    ensures
        ({
            let exact = xs.fold(lo, hi, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            let n = steps.len() as int;
            &&& exact.mass.above(0real) && y.wf()
            &&& Storage::F32.decode(at(steps, n).mass) > 0real
            &&& within_budget(steps, n, y, q, tolerance)
            &&& Cut::point(Storage::F32.decode(q)).sub(y).abs().le(tolerance)
        }),
{
    let exact = xs.fold(lo, hi, Cut::point(0real));
    let y = exact.numerator.div(exact.mass);
    let n = steps.len() as int;
    let pair = at(steps, n);
    let t = Storage::F32;
    let f = abs(t.decode(q) * t.decode(pair.mass) - t.decode(pair.numerator));
    lemma_signed(arch, steps, xs, lo, hi, shift);
    lemma_abs(deviation(steps, xs, lo, n, shift, y));
    lemma_point(f);
    lemma_add_order(signed(steps, n, y).abs(), charges(steps, xs, lo, n, shift, y), Cut::point(f));
    lemma_bound(arch, steps, n, y, q, tolerance);
}

/// Apply the same bound to the two independently evaluated Fold nodes and
/// their Div parent, not to a quotient reconstructed from physical words.
pub proof fn lemma_ordered_quotient(
    arch: TargetArch,
    steps: Seq<Step>,
    e: weighted::Environment,
    sums: weighted::Sums,
    xs: Samples,
    lo: int,
    hi: int,
    shift: Cut,
    mass: ValueId,
    numerator: ValueId,
    root: ValueId,
    q: int,
    tolerance: Cut,
)
    requires
        ordered(arch, steps, xs, lo, hi),
        xs.has_active(lo, hi),
        shift.wf(),
        has_positive(steps, steps.len() as int),
        Storage::F32.finite(q),
        tolerance.wf(),
        sufficient(steps, xs, lo, hi, shift, q, tolerance),
        sums.paired(e, xs, lo, hi),
        e.seeded(mass, sums.mass.step, lo, hi),
        e.seeded(numerator, sums.numerator.step, lo, hi),
        expr::node_at(e.nodes, root) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: numerator, rhs: mass },
        ),
    ensures
        ({
            let exact = xs.fold(lo, hi, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            &&& weighted::denotes(e.at(e.locals, mass), exact.mass)
            &&& weighted::denotes(e.at(e.locals, numerator), exact.numerator)
            &&& weighted::denotes(e.at(e.locals, root), y)
            &&& exact.mass.above(0real) && y.wf()
            &&& Storage::F32.decode(at(steps, steps.len() as int).mass) > 0real
            &&& Cut::point(Storage::F32.decode(q)).sub(y).abs().le(tolerance)
        }),
{
    lemma_budget(arch, steps, xs, lo, hi, shift, q, tolerance);
    lemma_quotient_bound(arch, steps, e, sums, xs, lo, hi, mass, numerator, root, q, tolerance);
}

} // verus!
