//! Precision of the uncast F32 history, without a source expression or a
//! positive seed. The reference mass sums the actual decoded weight words.
use super::*;

mod controls;

verus! {

/// `admissible` supplies nonnegativity and, on this path, word identity.
pub open spec fn bounded(steps: Seq<Step>) -> bool {
    &&& steps.len() <= 384
    &&& forall|i: int|
        0 <= i < steps.len() ==> {
            let s = #[trigger] steps[i];
            &&& s.half is None
            &&& Storage::F32.decode(s.weight) <= 129real / 128real
            &&& abs(Storage::F32.decode(s.value)) <= 1real
        }
}

pub open spec fn exact_mass(steps: Seq<Step>, end: int) -> real
    decreases end,
{
    if end <= 0 {
        0real
    } else {
        exact_mass(steps, end - 1) + Storage::F32.decode(steps[end - 1].weight)
    }
}

pub open spec fn has_one(steps: Seq<Step>, end: int) -> bool {
    exists|i: int| 0 <= i < end && Storage::F32.decode(#[trigger] steps[i].weight) == 1real
}

pub open spec fn rounded_step(s: Step, prior: Pair) -> bool {
    let t = Storage::F32;
    let w = t.decode(s.weight);
    let fused = w * t.decode(s.value) + t.decode(prior.numerator);
    let sum = t.decode(prior.mass) + w;
    &&& s.half is None && s.wide == s.weight
    &&& t.castable(fused) && t.castable(sum)
    &&& abs(t.decode(s.out.numerator) - fused) <= 1real / 32768real
    &&& abs(t.decode(s.out.mass) - sum) <= 1real / 32768real
}

// The two alternatives are not additive: the relative branch alone costs
// at most 512 * 2^-24, and the subnormal branch alone costs at most 2^-149.
proof fn cell(b: int, x: SpecRat, nz: bool)
    requires
        rat_wf(x),
        abs(rat_real(x)) <= 512real,
        rn_cell(Storage::F32, b, x, nz),
    ensures
        Storage::F32.castable(rat_real(x)),
        distance(b, x) <= 1real / 32768real,
        rat_real(x) == 0real ==> Storage::F32.decode(b) == 0real,
{
    reveal(vstd::arithmetic::power::pow);
    assert(512real < two(128) - two(103) && two(-149) < 1real / 32768real) by (compute);
    lemma_cell_error(b, x, nz);
    if rat_real(x) == 0real {
        lemma_zero(false);
        lemma_rn_cell_nearest(b, 0, x, nz);
    }
}

proof fn round_pair(arch: TargetArch, s: Step, prior: Pair)
    requires
        s.allowed(arch, prior),
        s.half is None,
        ({
            let t = Storage::F32;
            &&& abs(t.decode(s.weight) * t.decode(s.value) + t.decode(prior.numerator)) <= 512real
            &&& abs(t.decode(prior.mass) + t.decode(s.weight)) <= 512real
        }),
    ensures
        rounded_step(s, prior),
        Storage::F32.decode(s.weight) == 0real && Storage::F32.decode(prior.numerator) == 0real
            ==> Storage::F32.decode(s.out.numerator) == 0real,
{
    let t = Storage::F32;
    let w = s.weight;
    let v = s.value;
    let p = prior.numerator;
    let d = prior.mass;
    assert(s.wide == w);
    rounding::lemma_fma_exact(w, v, p);
    cell(
        s.out.numerator,
        rounding::fma_exact(w, v, p),
        ((w >= t.sign_bit()) != (v >= t.sign_bit())) && p >= t.sign_bit(),
    );
    lemma_binary_value(t, d);
    lemma_binary_value(t, w);
    lemma_rat_add(binary_value(t, d), binary_value(t, w));
    cell(
        s.out.mass,
        rat_add(binary_value(t, d), binary_value(t, w)),
        d >= t.sign_bit() && w >= t.sign_bit(),
    );
}

/// Includes the empty and all-masked prefixes. No lower bound on any
/// nonzero weight is needed to charge rounding or to bound the numerator.
pub proof fn lemma_prefix_bound(arch: TargetArch, steps: Seq<Step>, end: int)
    requires
        admissible(arch, steps),
        bounded(steps),
        0 <= end <= steps.len(),
    ensures
        end > 0 ==> rounded_step(steps[end - 1], at(steps, end - 1)),
        ({
            let t = Storage::F32;
            let pair = at(steps, end);
            let d = t.decode(pair.mass);
            let p = t.decode(pair.numerator);
            let m = exact_mass(steps, end);
            let drift = end as real / 32768real;
            &&& t.finite(pair.mass) && t.finite(pair.numerator)
            &&& 0real <= m <= end as real * (129real / 128real)
            &&& abs(d - m) <= drift
            &&& abs(p) <= m + drift
            &&& d >= 0real && (d > 0real) == has_positive(steps, end)
            &&& !has_positive(steps, end) ==> m == 0real && d == 0real && p == 0real
            &&& has_one(steps, end) ==> m >= 1real && d >= 63real / 64real
        }),
    decreases end,
{
    hide(fma_rn_f32);
    hide(add_rn_f32);
    lemma_point(0real);
    super::lemma_prefix(arch, steps, end, Cut::point(0real));
    let t = Storage::F32;
    if end == 0 {
        lemma_zero(false);
    } else {
        let i = end - 1;
        let s = steps[i];
        let prior = at(steps, i);
        lemma_prefix_bound(arch, steps, i);
        assert(s.allowed(arch, prior));
        let w = t.decode(s.weight);
        let v = t.decode(s.value);
        assert(-w <= w * v <= w) by (nonlinear_arith)
            requires
                w >= 0real,
                -1real <= v <= 1real,
        ;
        assert(exact_mass(steps, end) == exact_mass(steps, i) + w);
        round_pair(arch, s, prior);
        if !has_positive(steps, end) {
            assert(w == 0real);
            if has_positive(steps, i) {
                let j = choose|j: int| 0 <= j < i && t.decode(#[trigger] steps[j].weight) > 0real;
                assert(0 <= j < end && t.decode(steps[j].weight) > 0real);
            }
        }
        if has_one(steps, end) {
            let j = choose|j: int| 0 <= j < end && t.decode(#[trigger] steps[j].weight) == 1real;
            if j < i {
                assert(has_one(steps, i));
            }
        }
    }
}

/// Convert the two independent RN charges into a single signed residual
/// charge. `y` need not be a point or a quotient defined on this prefix.
pub proof fn lemma_step_bound(arch: TargetArch, steps: Seq<Step>, i: int, y: Cut)
    requires
        admissible(arch, steps),
        bounded(steps),
        0 <= i < steps.len(),
        y.wf(),
        y.abs().le(Cut::point(1real)),
    ensures
        rounded_step(steps[i], at(steps, i)),
        steps[i].error(at(steps, i), y).wf(),
        steps[i].error(at(steps, i), y).abs().le(Cut::point(1real / 16384real)),
{
    lemma_prefix_bound(arch, steps, i + 1);
    let s = steps[i];
    let prior = at(steps, i);
    let t = Storage::F32;
    let w = t.decode(s.weight);
    let dp = t.decode(s.out.numerator) - (w * t.decode(s.value) + t.decode(prior.numerator));
    let dd = t.decode(s.out.mass) - (t.decode(prior.mass) + w);
    let eps = 1real / 32768real;
    let b = Cut::point(eps);
    local_error(y, dp, dd, eps, eps);
    lemma_point(dp);
    lemma_point(dd);
    lemma_mul(y, Cut::point(dd));
    lemma_sub(Cut::point(dp), y.mul(Cut::point(dd)));
    lemma_point(eps);
    lemma_point(1real);
    lemma_point_order(0real, eps);
    lemma_abs(y);
    lemma_mul_order(y.abs(), Cut::point(1real), b);
    lemma_mul_one(b);
    lemma_mul(b, y.abs());
    lemma_add_order(b.mul(y.abs()), b, b);
    lemma_add(b, b.mul(y.abs()));
    lemma_add_points(eps, eps);
}

} // verus!
