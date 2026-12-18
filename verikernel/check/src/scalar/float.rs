//! Single-cell ideal values with absolute bounds on their finite F32 realizations.
//! Arithmetic failure or an insufficient rounding certificate is inconclusive.
use super::rounding::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::launch::TargetArch;
use verimath_check::numerics::affine::{self, Affine, Cell};
use verimath_check::numerics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, Debug)]
pub struct Float {
    pub ideal: Affine,
    pub error: CoreDy,
}

pub open spec fn models(
    v: Float,
    at: spec_fn(Cell) -> real,
    bits: int,
    ideal: Option<real>,
) -> bool {
    let x = affine::eval(v.ideal, at);
    &&& Storage::F32.finite(bits)
    &&& ideal == Some(x)
    &&& real_dy(v.error) >= 0real
    &&& abs(Storage::F32.decode(bits) - x) <= real_dy(v.error)
}

proof fn lemma_zero(d: CoreDy)
    requires
        d.m == 0,
    ensures
        real_dy(d) == 0real,
{
    lemma_dy_scale(d);
    assert(real_dy(d) == 0real) by (nonlinear_arith)
        requires
            d.m == 0,
            real_dy(d) == d.m as real * two(d.e as int),
    ;
}

pub fn immediate(bits: u32) -> (out: Option<Float>)
    ensures
        out is Some <==> Storage::F32.finite(bits as int),
        out is Some ==> real_dy(out->Some_0.error) == 0real,
        out is Some ==> forall|at: spec_fn(Cell) -> real| #[trigger]
            models(out->Some_0, at, bits as int, Some(Storage::F32.decode(bits as int))),
{
    let ideal = affine::constant(decode_f32(bits)?);
    let error = core_dy_zero();
    proof {
        lemma_zero(error);
    }
    Some(Float { ideal, error })
}

pub fn input(c: Cell) -> (v: Float)
    ensures
        real_dy(v.error) == 0real,
        forall|at: spec_fn(Cell) -> real| #[trigger] affine::eval(v.ideal, at) == at(c),
        forall|at: spec_fn(Cell) -> real, bits: int|
            Storage::F32.finite(bits) && Storage::F32.decode(bits) == at(c) ==> #[trigger] models(
                v,
                at,
                bits,
                Some(at(c)),
            ),
{
    let error = core_dy_zero();
    proof {
        lemma_zero(error);
    }
    Float { ideal: affine::variable(c), error }
}

// Coefficients must be exact, but upper bounds can be rounded outward.
fn add_up(a: CoreDy, b: CoreDy) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> real_dy(out->Some_0) >= real_dy(a) + real_dy(b),
{
    let r = dy_add_up(a, b)?;
    proof {
        lemma_dy_to_rat_wf(a);
        lemma_dy_to_rat_wf(b);
        lemma_rat_add(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_compare(rat_add(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(r));
    }
    Some(r)
}

fn mul_up(a: CoreDy, b: CoreDy) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> real_dy(out->Some_0) >= real_dy(a) * real_dy(b),
{
    let r = dy_mul_up(a, b)?;
    proof {
        lemma_dy_to_rat_wf(a);
        lemma_dy_to_rat_wf(b);
        lemma_rat_mul(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_compare(rat_mul(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(r));
    }
    Some(r)
}

fn magnitude(a: CoreDy) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> real_dy(out->Some_0) == abs(real_dy(a)),
{
    let r = dy_abs(a)?;
    proof {
        let x = dy_to_rat(a);
        lemma_dy_to_rat_wf(a);
        lemma_rat_abs(x);
        lemma_rat_order_props(dy_to_rat(r), rat_abs(x));
        lemma_rat_compare(dy_to_rat(r), rat_abs(x));
        lemma_rat_compare(rat_abs(x), dy_to_rat(r));
    }
    Some(r)
}

// A constant bounds its ideal value exactly. For a variable, bound its
// *realization* instead: the ideal need not itself be in the F32 range.
spec fn weight(v: Affine) -> real {
    if v.variable is Some {
        two(128)
    } else {
        abs(real_dy(v.bias))
    }
}

fn weighted(v: Affine, error: CoreDy) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> real_dy(out->Some_0) >= weight(v) * real_dy(error),
{
    if error.m == 0 {
        proof {
            lemma_zero(error);
        }
        return Some(error);
    }
    let w = if v.variable.is_some() {
        let limit = CoreDy { m: 1, e: 128 };
        proof {
            lemma_dy_scale(limit);
            assert(real_dy(limit) == two(128)) by (nonlinear_arith)
                requires
                    limit.m == 1,
                    real_dy(limit) == limit.m as real * two(128),
            ;
        }
        limit
    } else {
        magnitude(v.bias)?
    };
    mul_up(w, error)
}

spec fn propagated(a: Float, b: Float, c: Float) -> real {
    let cross = if a.ideal.variable is None && b.ideal.variable is None {
        real_dy(a.error) * real_dy(b.error)
    } else {
        0real
    };
    weight(a.ideal) * real_dy(b.error) + weight(b.ideal) * real_dy(a.error) + cross + real_dy(
        c.error,
    )
}

fn propagation(a: Float, b: Float, c: Float) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> a.ideal.variable is None || b.ideal.variable is None,
        out is Some ==> real_dy(out->Some_0) >= propagated(a, b, c),
{
    if a.ideal.variable.is_some() && b.ideal.variable.is_some() {
        return None;
    }
    let ab = weighted(a.ideal, b.error)?;
    let ba = weighted(b.ideal, a.error)?;
    let mut p = add_up(ab, ba)?;
    if a.ideal.variable.is_none() && b.ideal.variable.is_none() {
        p = add_up(p, mul_up(a.error, b.error)?)?;
    }
    add_up(p, c.error)
}

proof fn lemma_product(x: real, y: real, u: real, v: real, ex: real, ey: real, w: real)
    requires
        abs(u - x) <= ex,
        abs(v - y) <= ey,
        abs(u) <= w,
    ensures
        abs(u * v - x * y) <= w * ey + abs(y) * ex,
{
    // u*v - x*y = u*(v-y) + y*(u-x).
    assert(abs(u * v - x * y) <= w * ey + abs(y) * ex) by (nonlinear_arith)
        requires
            abs(u - x) <= ex,
            abs(v - y) <= ey,
            abs(u) <= w,
    ;
}

proof fn lemma_propagation(
    a: Float,
    b: Float,
    c: Float,
    at: spec_fn(Cell) -> real,
    i: int,
    j: int,
    k: int,
)
    requires
        a.ideal.variable is None || b.ideal.variable is None,
        models(a, at, i, Some(affine::eval(a.ideal, at))),
        models(b, at, j, Some(affine::eval(b.ideal, at))),
        models(c, at, k, Some(affine::eval(c.ideal, at))),
    ensures
        ({
            let t = Storage::F32;
            let ideal = affine::eval(a.ideal, at) * affine::eval(b.ideal, at) + affine::eval(
                c.ideal,
                at,
            );
            abs(t.decode(i) * t.decode(j) + t.decode(k) - ideal) <= propagated(a, b, c)
        }),
{
    let x = affine::eval(a.ideal, at);
    let y = affine::eval(b.ideal, at);
    let u = Storage::F32.decode(i);
    let v = Storage::F32.decode(j);
    let ex = real_dy(a.error);
    let ey = real_dy(b.error);
    if b.ideal.variable is Some {
        lemma_f32_range(j);
        lemma_product(y, x, v, u, ey, ex, two(128));
        assert(u * v == v * u && x * y == y * x) by (nonlinear_arith);
    } else if a.ideal.variable is Some {
        lemma_f32_range(i);
        lemma_product(x, y, u, v, ex, ey, two(128));
    } else {
        lemma_product(x, y, u, v, ex, ey, abs(x) + ex);
        assert((abs(x) + ex) * ey == abs(x) * ey + ex * ey) by (nonlinear_arith);
    }
}

// Cancel shared cell coefficients before bounding the distance to a trial.
fn distance(ideal: Affine, trial: Float) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> forall|at: spec_fn(Cell) -> real|
            #![trigger affine::eval(ideal, at)]
            abs(affine::eval(ideal, at) - affine::eval(trial.ideal, at)) + real_dy(trial.error)
                <= real_dy(out->Some_0),
{
    let diff = affine::sub(ideal, trial.ideal)?;
    if diff.variable.is_some() {
        return None;
    }
    let d = add_up(magnitude(diff.bias)?, trial.error)?;
    proof {
        assert forall|at: spec_fn(Cell) -> real| #[trigger]
            affine::eval(ideal, at) - affine::eval(trial.ideal, at) == real_dy(diff.bias) by {
            assert(affine::eval(diff, at) == real_dy(diff.bias));
        }
    }
    Some(d)
}

fn smaller(x: Option<CoreDy>, y: Option<CoreDy>) -> (r: Option<CoreDy>)
    ensures
        r == x || r == y,
{
    match (x, y) {
        (Some(a), Some(b)) => if exact::cmp(a, b) <= 0 {
            x
        } else {
            y
        },
        (None, _) => y,
        (_, None) => x,
    }
}

/// A successful transfer covers every target and every modeled combination
/// of input words, not just the witness establishing that execution can step.
pub open spec fn fma_correct(a: Float, b: Float, c: Float, r: Float) -> bool {
    &&& forall|at: spec_fn(Cell) -> real| #[trigger]
        affine::eval(r.ideal, at) == affine::eval(a.ideal, at) * affine::eval(b.ideal, at)
            + affine::eval(c.ideal, at)
    &&& forall|at: spec_fn(Cell) -> real, arch: TargetArch, i: int, j: int, k: int|
        #![trigger affine::eval(a.ideal, at), fma_rn_f32(arch, i, j, k)]
        models(a, at, i, Some(affine::eval(a.ideal, at))) && models(
            b,
            at,
            j,
            Some(affine::eval(b.ideal, at)),
        ) && models(c, at, k, Some(affine::eval(c.ideal, at))) ==> {
            let result = fma_rn_f32(arch, i, j, k);
            &&& exists|word: int| result.allows(word)
            &&& forall|word: int| #[trigger]
                result.allows(word) ==> models(r, at, word, Some(affine::eval(r.ideal, at)))
        }
}

pub fn fma(a: Float, b: Float, c: Float) -> (out: Option<Float>)
    ensures
        out is Some ==> fma_correct(a, b, c, out->Some_0),
{
    if a.error.m < 0 || b.error.m < 0 || c.error.m < 0 {
        return None;
    }
    let product = affine::mul(a.ideal, b.ideal)?;
    let ideal = affine::add(product, c.ideal)?;
    let p = propagation(a, b, c)?;
    let da = distance(ideal, a);
    let db = distance(ideal, b);
    let dc = distance(ideal, c);
    let d = smaller(smaller(da, db), dc)?;
    let radius = add_up(d, p)?;
    if !admissible_radius(radius) {
        return None;
    }
    let r = Float { ideal, error: add_up(radius, p)? };
    proof {
        assert forall|at: spec_fn(Cell) -> real| #[trigger]
            affine::eval(ideal, at) == affine::eval(a.ideal, at) * affine::eval(b.ideal, at)
                + affine::eval(c.ideal, at) by {
            assert(affine::eval(ideal, at) == affine::eval(product, at) + affine::eval(
                c.ideal,
                at,
            ));
        }
        assert forall|at: spec_fn(Cell) -> real, arch: TargetArch, i: int, j: int, k: int|
            #![trigger affine::eval(a.ideal, at), fma_rn_f32(arch, i, j, k)]
            models(a, at, i, Some(affine::eval(a.ideal, at))) && models(
                b,
                at,
                j,
                Some(affine::eval(b.ideal, at)),
            ) && models(c, at, k, Some(affine::eval(c.ideal, at))) implies {
            let result = fma_rn_f32(arch, i, j, k);
            &&& exists|word: int| result.allows(word)
            &&& forall|word: int| #[trigger]
                result.allows(word) ==> models(r, at, word, Some(affine::eval(r.ideal, at)))
        } by {
            let trial = if da == Some(d) {
                i
            } else if db == Some(d) {
                j
            } else {
                k
            };
            let t = Storage::F32;
            let x = affine::eval(ideal, at);
            let fused = t.decode(i) * t.decode(j) + t.decode(k);
            assert(abs(x - t.decode(trial)) <= real_dy(d));
            lemma_propagation(a, b, c, at, i, j, k);
            assert(abs(fused - x) <= real_dy(p));
            let word = lemma_fma_trial_radius(arch, i, j, k, trial, real_dy(radius));
            assert(fma_rn_f32(arch, i, j, k).allows(word));
        }
        assert(fma_correct(a, b, c, r));
    }
    Some(r)
}

/// Sufficient for an absolute tolerance and for castability of the ideal.
pub fn eligible(v: Float, abs_tol: CoreDy) -> (ok: bool)
    ensures
        ok <==> 0real <= real_dy(v.error) < two(103) && real_dy(v.error) <= real_dy(abs_tol),
        ok ==> forall|at: spec_fn(Cell) -> real, bits: int, ideal: Option<real>| #[trigger]
            models(v, at, bits, ideal) ==> Storage::F32.castable(ideal->Some_0) && abs(
                Storage::F32.decode(bits) - ideal->Some_0,
            ) <= real_dy(abs_tol),
{
    if !admissible_radius(v.error) || exact::cmp(v.error, abs_tol) > 0 {
        return false;
    }
    proof {
        reveal(vstd::arithmetic::power::pow);
        assert(two(104) == 2real * two(103)) by (compute);
        assert forall|at: spec_fn(Cell) -> real, bits: int, ideal: Option<real>| #[trigger]
            models(v, at, bits, ideal) implies Storage::F32.castable(ideal->Some_0) by {
            lemma_f32_range(bits);
        }
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn x() -> Float {
        input(Cell {
            buffer: 1,
            index: 0,
        })
    }

    fn imm(bits: u32) -> Float {
        immediate(bits).unwrap()
    }

    #[test]
    fn cancellation_preserves_half_ulp_even_with_reversed_operands() {
        let half = CoreDy { m: 1, e: -24 };
        let one = imm(0x3f800000);
        for (a, b, bias) in [(x(), one, 0x33800000), (one, x(), 0xb3800000)] {
            let r = fma(a, b, imm(bias)).unwrap();
            assert!(affine::equivalent(
                r.ideal,
                affine::add(x().ideal, imm(bias).ideal).unwrap()
            ));
            assert_eq!(exact::cmp(r.error, half), 0);
            assert!(eligible(r, half));
            assert!(!eligible(r, CoreDy { m: 1, e: -25 }));
        }
    }

    #[test]
    fn signed_zero_and_negative_multiplier() {
        let neg_zero = imm(0x80000000);
        let r = fma(neg_zero, x(), neg_zero).unwrap();
        assert!(affine::equivalent(r.ideal, imm(0).ideal));
        assert!(eligible(r, core_dy_zero()));
        let minus_one = imm(0xbf800000);
        let r = fma(x(), minus_one, x()).unwrap();
        assert!(affine::equivalent(r.ideal, imm(0).ideal));
        assert_eq!(exact::cmp(r.error, CoreDy { m: 1, e: 0 }), 0);
    }

    #[test]
    fn propagation_accounts_for_inexact_arguments_and_trial() {
        let a = Float {
            error: CoreDy { m: 1, e: -4 },
            ..imm(0)
        };
        let b = imm(0xc0000000);
        let c = Float {
            error: CoreDy { m: 1, e: -3 },
            ..x()
        };
        for r in [fma(a, b, c).unwrap(), fma(b, a, c).unwrap()] {
            assert!(affine::equivalent(r.ideal, x().ideal));
            assert_eq!(exact::cmp(r.error, CoreDy { m: 5, e: -3 }), 0);
        }
    }

    #[test]
    fn inconclusive_for_nonfinite_overflow_or_missing_affine_certificate() {
        assert!(immediate(0xff800000).is_none());
        assert!(immediate(0x7fc00001).is_none());
        assert!(fma(imm(0x7f7fffff), imm(0x40000000), imm(0)).is_none());
        assert!(fma(x(), x(), imm(0)).is_none());
        assert!(fma(x(), imm(0x40000000), imm(0)).is_none());
        let negative = Float {
            error: CoreDy { m: -1, e: -24 },
            ..x()
        };
        assert!(fma(negative, imm(0), x()).is_none());
    }
}
