//! Charge weight discrepancies relative to the uncast words, but pay the
//! resulting bound from the actual rounded mass.
use super::*;

verus! {

pub open spec fn local(s: Step, prior: Pair, xs: Samples, key: int, shift: Cut, y: Cut) -> bool {
    let w = Storage::F32.decode(s.weight);
    let e = s.error(prior, y);
    &&& e.wf()
    &&& e.abs().le(Cut::point(1real / 16384real))
    &&& xs.active[key] ==> {
        &&& xs.values[key].sub(y).abs().le(Cut::point(2real))
        &&& Cut::point(w).sub(xs.term(key, shift).mass).abs().le(
            Cut::point(w / 256real + 1real / 1048576real),
        )
    }
}

proof fn centered(x: Cut, v: Cut, a: real)
    requires
        x.wf(),
        v.wf(),
        a >= 0real,
        x.abs().le(Cut::point(a)),
        v.abs().le(Cut::point(2real)),
    ensures
        x.mul(v).abs().wf(),
        x.mul(v).abs().le(Cut::point(a * 2real)),
{
    lemma_abs(x);
    lemma_abs(v);
    lemma_mul(x, v);
    lemma_mul_neg(x, v);
    lemma_abs(x.mul(v));
    lemma_mul(x.abs(), v.abs());
    assert(x.mul(v).abs() == x.abs().mul(v.abs()));
    lemma_point(a);
    lemma_point(2real);
    lemma_point_order(0real, a);
    lemma_mul_order(x.abs(), Cut::point(a), v.abs());
    lemma_mul(Cut::point(a), v.abs());
    lemma_mul_order(v.abs(), Cut::point(2real), Cut::point(a));
    lemma_mul_points(2real, a);
}

proof fn term_bound(
    arch: TargetArch,
    steps: Seq<Step>,
    xs: Samples,
    lo: int,
    hi: int,
    i: int,
    shift: Cut,
    y: Cut,
)
    requires
        ordered(arch, steps, xs, lo, hi),
        0 <= i < steps.len(),
        shift.wf(),
        y.wf(),
        local(steps[i], at(steps, i), xs, lo + i, shift, y),
    ensures
        ({
            let m = mismatch(steps[i], xs, lo + i, shift, y);
            let w = Storage::F32.decode(steps[i].weight);
            &&& m.abs().wf()
            &&& m.abs().le(Cut::point(w / 128real + 1real / 524288real))
            &&& !xs.active[lo + i] ==> m == Cut::point(0real)
        }),
{
    let s = steps[i];
    let k = lo + i;
    let w = Storage::F32.decode(s.weight);
    let v = xs.values[k];
    assert(s.allowed(arch, at(steps, i)));
    assert(v == Cut::point(Storage::F32.decode(s.value)));
    lemma_point(Storage::F32.decode(s.value));
    lemma_sub(v, y);
    if xs.active[k] {
        sums::lemma_term(xs, k, shift);
        lemma_point(w);
        lemma_sub(Cut::point(w), xs.term(k, shift).mass);
        centered(
            Cut::point(w).sub(xs.term(k, shift).mass),
            v.sub(y),
            w / 256real + 1real / 1048576real,
        );
    } else {
        assert(w == 0real);
        lemma_add_points(0real, 0real);
        lemma_mul_zero(v.sub(y));
        lemma_point(0real);
        lemma_abs_point(0real);
        lemma_point_order(0real, 1real / 524288real);
    }
}

proof fn add_bound(x: Cut, y: Cut, a: real, b: real)
    requires
        x.wf(),
        y.wf(),
        x.le(Cut::point(a)),
        y.le(Cut::point(b)),
    ensures
        x.add(y).wf(),
        x.add(y).le(Cut::point(a + b)),
{
    lemma_point(a);
    lemma_point(b);
    lemma_add(x, y);
    lemma_add_order(x, Cut::point(a), y);
    lemma_add(Cut::point(a), y);
    lemma_add_order(y, Cut::point(b), Cut::point(a));
    lemma_add_points(b, a);
}

// Two times the weight floor plus one full update error per slot.
spec fn allowance(total: real, n: int) -> real {
    total / 128real + n as real * 33real / 524288real
}

proof fn charge_prefix(
    arch: TargetArch,
    steps: Seq<Step>,
    xs: Samples,
    lo: int,
    hi: int,
    shift: Cut,
    y: Cut,
    f: spec_fn(int) -> real,
    end: int,
)
    requires
        ordered(arch, steps, xs, lo, hi),
        shift.wf(),
        y.wf(),
        0 <= end <= steps.len(),
        f(0) == 0real,
        forall|i: int|
            0 <= i < steps.len() ==> f(i + 1) == f(i) + Storage::F32.decode(
                #[trigger] steps[i].weight,
            ),
        forall|i: int|
            0 <= i < steps.len() ==> local(#[trigger] steps[i], at(steps, i), xs, lo + i, shift, y),
    ensures
        charges(steps, xs, lo, end, shift, y).wf(),
        charges(steps, xs, lo, end, shift, y).le(Cut::point(allowance(f(end), end))),
    decreases end,
{
    if end == 0 {
        lemma_point(0real);
    } else {
        let i = end - 1;
        let s = steps[i];
        let w = Storage::F32.decode(s.weight);
        let b = charges(steps, xs, lo, i, shift, y);
        let m = mismatch(s, xs, lo + i, shift, y).abs();
        let e = s.error(at(steps, i), y);
        let a = allowance(f(i), i);
        let c = w / 128real + 1real / 524288real;
        charge_prefix(arch, steps, xs, lo, hi, shift, y, f, i);
        term_bound(arch, steps, xs, lo, hi, i, shift, y);
        lemma_abs(e);
        add_bound(b, m, a, c);
        add_bound(b.add(m), e.abs(), a + c, 1real / 16384real);
        assert(f(end) == f(i) + w);
        assert(allowance(f(end), end) == a + c + 1real / 16384real);
    }
}

proof fn endpoint(total: real, n: int, d: real)
    requires
        0 <= n <= 384,
        d >= 63real / 64real,
        total <= d + n as real / 32768real,
    ensures
        allowance(total, n) <= d / 25real,
{
    // At the shortest allowed mass and longest row, all floors can coincide.
    assert(allowance(63real / 64real + 384real / 32768real, 384) == 1047real / 32768real);
    assert(1047real / 32768real < (63real / 64real) / 25real);
}

/// `f` is the exact prefix sum of decoded inputs, not the rounded accumulator.
/// Only the full row needs a quotient, and only its final mass needs a floor.
pub proof fn lemma_precision(
    arch: TargetArch,
    steps: Seq<Step>,
    xs: Samples,
    lo: int,
    hi: int,
    shift: Cut,
    y: Cut,
    f: spec_fn(int) -> real,
)
    requires
        ordered(arch, steps, xs, lo, hi),
        xs.has_active(lo, hi),
        shift.wf(),
        xs.fold(lo, hi, Cut::point(0real)).normalized() == Some(y),
        steps.len() <= 384,
        Storage::F32.decode(at(steps, steps.len() as int).mass) >= 63real / 64real,
        f(0) == 0real,
        forall|i: int|
            0 <= i < steps.len() ==> f(i + 1) == f(i) + Storage::F32.decode(
                #[trigger] steps[i].weight,
            ),
        f(steps.len() as int) <= Storage::F32.decode(at(steps, steps.len() as int).mass)
            + steps.len() as real / 32768real,
        forall|i: int|
            0 <= i < steps.len() ==> local(#[trigger] steps[i], at(steps, i), xs, lo + i, shift, y),
    ensures
        y.wf(),
        signed(steps, steps.len() as int, y).wf(),
        signed(steps, steps.len() as int, y).abs().le(
            Cut::point(Storage::F32.decode(at(steps, steps.len() as int).mass) / 25real),
        ),
{
    let n = steps.len() as int;
    let d = Storage::F32.decode(at(steps, n).mass);
    lemma_signed(arch, steps, xs, lo, hi, shift);
    charge_prefix(arch, steps, xs, lo, hi, shift, y, f, n);
    endpoint(f(n), n, d);
    lemma_point_order(allowance(f(n), n), d / 25real);
}

} // verus!
