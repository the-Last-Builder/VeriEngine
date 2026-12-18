//! Zero-seeded scalar accumulation. Each row records the actual words; the
//! inputs to both updates come from the preceding row, never a fresh choice.
use super::*;
use verimath_model::analysis::exponential::weighted::Samples;
use verimath_model::opspec::expr::{self, weighted};
use verimath_model::opspec::{BinaryOp, Expr, ValueId};

mod controls;
pub mod execution;
pub mod pairing;

verus! {

pub ghost struct Pair {
    pub numerator: int,
    pub mass: int,
}

impl Pair {
    pub open spec fn totals(self) -> Totals {
        decoded(Storage::F32.decode(self.numerator), Storage::F32.decode(self.mass))
    }
}

pub ghost struct Step {
    pub weight: int,
    pub value: int,
    pub half: int,
    pub wide: int,
    pub out: Pair,
}

impl Step {
    pub open spec fn allowed(self, arch: TargetArch, prior: Pair) -> bool {
        &&& Storage::F32.decode(self.weight) >= 0real
        &&& cvt_rn_bf16_f32(arch, self.weight).allows(self.half)
        &&& cvt_f32_bf16(arch, self.half).allows(self.wide)
        &&& fma_rn_f32(arch, self.wide, self.value, prior.numerator).allows(self.out.numerator)
        &&& add_rn_f32(arch, prior.mass, self.weight).allows(self.out.mass)
    }

    /// Signed cast and FMA errors in the numerator, minus y times the
    /// signed addition error in the mass. The latter sees no cast.
    pub open spec fn error(self, prior: Pair, y: Cut) -> Cut {
        let t = Storage::F32;
        let w = t.decode(self.weight);
        let v = t.decode(self.value);
        let cast = Storage::Bf16.decode(self.half) - w;
        let fma = t.decode(self.out.numerator) - (t.decode(self.wide) * v + t.decode(
            prior.numerator,
        ));
        let add = t.decode(self.out.mass) - (t.decode(prior.mass) + w);
        Cut::point(cast * v + fma).sub(y.mul(Cut::point(add)))
    }
}

pub open spec fn at(steps: Seq<Step>, end: int) -> Pair {
    if end <= 0 {
        Pair { numerator: 0, mass: 0 }
    } else {
        steps[end - 1].out
    }
}

pub open spec fn admissible(arch: TargetArch, steps: Seq<Step>) -> bool {
    forall|i: int| 0 <= i < steps.len() ==> #[trigger] steps[i].allowed(arch, at(steps, i))
}

pub open spec fn has_positive(steps: Seq<Step>, end: int) -> bool {
    exists|i: int| 0 <= i < end && Storage::F32.decode(#[trigger] steps[i].weight) > 0real
}

/// Sum the signed contributions before taking an absolute value. The same
/// target is used even on prefixes with no defined quotient of their own.
pub open spec fn signed(steps: Seq<Step>, end: int, y: Cut) -> Cut
    decreases end,
{
    if end <= 0 {
        Cut::point(0real)
    } else {
        let i = end - 1;
        let s = steps[i];
        let w = Cut::point(Storage::F32.decode(s.weight));
        let v = Cut::point(Storage::F32.decode(s.value));
        signed(steps, i, y).add(w.mul(v.sub(y))).add(s.error(at(steps, i), y))
    }
}

pub proof fn lemma_prefix(arch: TargetArch, steps: Seq<Step>, end: int, y: Cut)
    requires
        admissible(arch, steps),
        0 <= end <= steps.len(),
        y.wf(),
    ensures
        ({
            let pair = at(steps, end);
            let t = Storage::F32;
            &&& t.finite(pair.numerator) && t.finite(pair.mass)
            &&& t.decode(pair.mass) >= 0real
            &&& (t.decode(pair.mass) > 0real) == has_positive(steps, end)
            &&& signed(steps, end, y).wf()
            &&& pair.totals().residual(y) == signed(steps, end, y)
        }),
    decreases end,
{
    let t = Storage::F32;
    if end == 0 {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
        lemma_point(0real);
        lemma_mul_zero(y);
        lemma_add_points(0real, 0real);
    } else {
        let i = end - 1;
        let s = steps[i];
        let prior = at(steps, i);
        lemma_prefix(arch, steps, i, y);
        assert(s.allowed(arch, prior));
        lemma_step(
            arch,
            y,
            prior.numerator,
            prior.mass,
            s.weight,
            s.value,
            s.half,
            s.wide,
            s.out.numerator,
            s.out.mass,
        );
        assert(has_positive(steps, end) == (has_positive(steps, i) || t.decode(s.weight) > 0real))
            by {
            if has_positive(steps, end) {
                let j = choose|j: int| 0 <= j < end && t.decode(#[trigger] steps[j].weight) > 0real;
                if j < i {
                    assert(has_positive(steps, i));
                }
            } else if has_positive(steps, i) {
                let j = choose|j: int| 0 <= j < i && t.decode(#[trigger] steps[j].weight) > 0real;
                assert(0 <= j < end && t.decode(steps[j].weight) > 0real);
            }
        }
    }
}

/// Charge the candidate word's final discrepancy against the *actual*
/// rounded pair. No division instruction or particular rounding is assumed.
/// This scaled inequality alone says nothing at zero mass.
pub open spec fn within_budget(steps: Seq<Step>, end: int, y: Cut, q: int, tolerance: Cut) -> bool {
    let pair = at(steps, end);
    let t = Storage::F32;
    let d = t.decode(pair.mass);
    let final_error = abs(t.decode(q) * d - t.decode(pair.numerator));
    signed(steps, end, y).abs().add(Cut::point(final_error)).le(tolerance.mul(Cut::point(d)))
}

pub proof fn lemma_bound(
    arch: TargetArch,
    steps: Seq<Step>,
    end: int,
    y: Cut,
    q: int,
    tolerance: Cut,
)
    requires
        admissible(arch, steps),
        0 <= end <= steps.len(),
        has_positive(steps, end),
        y.wf(),
        Storage::F32.finite(q),
        tolerance.wf(),
        within_budget(steps, end, y, q, tolerance),
    ensures
        Storage::F32.decode(at(steps, end).mass) > 0real,
        Cut::point(Storage::F32.decode(q)).sub(y).abs().le(tolerance),
{
    lemma_prefix(arch, steps, end, y);
    let t = Storage::F32;
    let pair = at(steps, end);
    lemma_decoded_bound(y, t.decode(pair.numerator), t.decode(pair.mass), t.decode(q), tolerance);
}

/// The paired leaves belong to the independent expression, not the physical
/// steps. Relating those steps to the leaves and proving the numerical budget
/// (including the final word) are separate obligations.
pub proof fn lemma_quotient_bound(
    arch: TargetArch,
    steps: Seq<Step>,
    e: weighted::Environment,
    sums: weighted::Sums,
    xs: Samples,
    lo: int,
    hi: int,
    mass: ValueId,
    numerator: ValueId,
    root: ValueId,
    q: int,
    tolerance: Cut,
)
    requires
        admissible(arch, steps),
        has_positive(steps, steps.len() as int),
        sums.paired(e, xs, lo, hi),
        xs.has_active(lo, hi),
        e.seeded(mass, sums.mass.step, lo, hi),
        e.seeded(numerator, sums.numerator.step, lo, hi),
        expr::node_at(e.nodes, root) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: numerator, rhs: mass },
        ),
        Storage::F32.finite(q),
        tolerance.wf(),
        ({
            let exact = xs.fold(lo, hi, Cut::point(0real));
            within_budget(steps, steps.len() as int, exact.numerator.div(exact.mass), q, tolerance)
        }),
    ensures
        ({
            let exact = xs.fold(lo, hi, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            &&& weighted::denotes(e.at(e.locals, mass), exact.mass)
            &&& weighted::denotes(e.at(e.locals, numerator), exact.numerator)
            &&& weighted::denotes(e.at(e.locals, root), y)
            &&& exact.mass.above(0real)
            &&& Storage::F32.decode(at(steps, steps.len() as int).mass) > 0real
            &&& Cut::point(Storage::F32.decode(q)).sub(y).abs().le(tolerance)
        }),
{
    lemma_point(0real);
    weighted::lemma_quotient(e, sums, xs, lo, hi, mass, numerator, root, Cut::point(0real));
    let exact = xs.fold(lo, hi, Cut::point(0real));
    lemma_bound(arch, steps, steps.len() as int, exact.numerator.div(exact.mass), q, tolerance);
}

} // verus!
