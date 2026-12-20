//! Algebraic sums and products with bounds on the realization and its error.
//! Arithmetic failure or an insufficient rounding certificate is inconclusive.
use super::rounding::*;
use crate::model_proofs::hardware::scalar::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::launch::TargetArch;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::affine::{self, Affine, Cell};
use verimath_check::numerics::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use verimath_model::CoreValueRange;
use vstd::prelude::*;

mod cell;
pub mod packed;
pub(super) mod sfu;
pub mod symbolic;

verus! {

#[derive(Copy, Clone, Debug)]
pub struct Float {
    pub ideal: Affine,
    pub error: CoreDy,
    pub bound: CoreDy,
}

/// The storage format determines the realization, not the ideal expression.
pub open spec fn stored(
    v: Float,
    at: spec_fn(Cell) -> real,
    d: Storage,
    bits: int,
    ideal: Option<Cut>,
) -> bool {
    let x = affine::eval(v.ideal, at);
    &&& d == Storage::F32 || d == Storage::Bf16
    &&& d.finite(bits)
    &&& ideal == Some(Cut::point(x))
    &&& abs(d.decode(bits)) <= real_dy(v.bound)
    &&& real_dy(v.error) >= 0real
    &&& abs(d.decode(bits) - x) <= real_dy(v.error)
}

pub open spec fn models(
    v: Float,
    at: spec_fn(Cell) -> real,
    bits: int,
    ideal: Option<Cut>,
) -> bool {
    stored(v, at, Storage::F32, bits, ideal)
}

/// Widening changes neither the realization nor its error, even when the
/// original BF16 word came from a lossy cast.
pub proof fn lemma_widen(
    arch: TargetArch,
    v: Float,
    at: spec_fn(Cell) -> real,
    bits: int,
    ideal: Option<Cut>,
) -> (wide: int)
    requires
        stored(v, at, Storage::Bf16, bits, ideal),
    ensures
        cvt_f32_bf16(arch, bits).allows(wide),
        wide == bits * 65536,
        models(v, at, wide, ideal),
        forall|y: int| #[trigger] cvt_f32_bf16(arch, bits).allows(y) ==> y == wide,
{
    crate::model_proofs::hardware::scalar::lemma_widen(arch, bits)
}

/// Only a successful cast certificate supplies a narrowing guarantee.
pub proof fn lemma_narrow(
    arch: TargetArch,
    v: Float,
    r: Float,
    at: spec_fn(Cell) -> real,
    bits: int,
    ideal: Option<Cut>,
) -> (half: int)
    requires
        packed::cast_correct(arch, v, r),
        models(v, at, bits, ideal),
    ensures
        cvt_rn_bf16_f32(arch, bits).allows(half),
        forall|b: int| #[trigger]
            cvt_rn_bf16_f32(arch, bits).allows(b) ==> stored(r, at, Storage::Bf16, b, ideal),
{
    assert(models(v, at, bits, Some(ideal->Some_0)));
    let result = cvt_rn_bf16_f32(arch, bits);
    assert forall|b: int| #[trigger] result.allows(b) implies stored(
        r,
        at,
        Storage::Bf16,
        b,
        ideal,
    ) by {
        assert(0 <= b < 65536);
        assert(packed::bf16_models(r, at, b as u16, ideal->Some_0));
    }
    choose|b: int| result.allows(b)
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
            models(
                out->Some_0,
                at,
                bits as int,
                Some(Cut::point(Storage::F32.decode(bits as int))),
            ),
{
    let decoded = decode_f32(bits)?;
    let ideal = affine::constant(decoded);
    let bound = match magnitude(decoded) {
        Some(d) => d,
        None => {
            proof {
                lemma_f32_range(bits as int);
            }
            power_of_two(128)
        },
    };
    let error = core_dy_zero();
    proof {
        lemma_zero(error);
    }
    Some(Float { ideal, error, bound })
}

fn power_of_two(e: i64) -> (v: CoreDy)
    ensures
        real_dy(v) == two(e as int),
{
    let v = CoreDy { m: 1, e };
    proof {
        lemma_dy_scale(v);
        assert(real_dy(v) == two(e as int)) by (nonlinear_arith)
            requires
                v.m == 1,
                real_dy(v) == v.m as real * two(e as int),
        ;
    }
    v
}

pub open spec fn in_range(r: Option<CoreValueRange>, x: real) -> bool {
    match r {
        Some(b) => real_dy(b.lo) <= x <= real_dy(b.hi),
        None => true,
    }
}

// A failed endpoint magnitude loses precision, never a possible input word.
fn envelope(range: Option<CoreValueRange>) -> (v: CoreDy)
    ensures
        0real <= real_dy(v),
        forall|bits: int| #[trigger]
            Storage::F32.finite(bits) && in_range(range, Storage::F32.decode(bits)) ==> abs(
                Storage::F32.decode(bits),
            ) <= real_dy(v),
{
    let full = power_of_two(128);
    proof {
        assert(Storage::F32.finite(0)) by (compute);
        assert forall|bits: int| #[trigger] Storage::F32.finite(bits) implies abs(
            Storage::F32.decode(bits),
        ) <= real_dy(full) by {
            lemma_f32_range(bits);
        }
        assert(abs(Storage::F32.decode(0)) <= real_dy(full));
    }
    if let Some(r) = range {
        if let (Some(a), Some(b)) = (magnitude(r.lo), magnitude(r.hi)) {
            let m = if exact::cmp(a, b) >= 0 {
                a
            } else {
                b
            };
            if exact::cmp(m, full) < 0 {
                return m;
            }
        }
    }
    full
}

pub fn input(c: Cell, range: Option<CoreValueRange>) -> (v: Float)
    ensures
        real_dy(v.error) == 0real,
        forall|at: spec_fn(Cell) -> real| #[trigger] affine::eval(v.ideal, at) == at(c),
        forall|at: spec_fn(Cell) -> real, bits: int|
            Storage::F32.finite(bits) && Storage::F32.decode(bits) == at(c) && in_range(
                range,
                at(c),
            ) ==> #[trigger] models(v, at, bits, Some(Cut::point(at(c)))),
        forall|at: spec_fn(Cell) -> real, d: Storage, bits: int|
            (d == Storage::F32 || d == Storage::Bf16) && d.finite(bits) && d.decode(bits) == at(c)
                && in_range(range, at(c)) ==> #[trigger] stored(
                v,
                at,
                d,
                bits,
                Some(Cut::point(at(c))),
            ),
{
    let error = core_dy_zero();
    let v = Float { ideal: affine::variable(c), error, bound: envelope(range) };
    proof {
        lemma_zero(error);
        assert forall|at: spec_fn(Cell) -> real, d: Storage, bits: int|
            (d == Storage::F32 || d == Storage::Bf16) && d.finite(bits) && d.decode(bits) == at(c)
                && in_range(range, at(c)) implies #[trigger] stored(
            v,
            at,
            d,
            bits,
            Some(Cut::point(at(c))),
        ) by {
            if d == Storage::Bf16 {
                lemma_widen_value(bits);
            }
        }
    }
    v
}

// Coefficients must be exact, but upper bounds can be rounded outward.
pub(super) fn add_up(a: CoreDy, b: CoreDy) -> (out: Option<CoreDy>)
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

pub(super) fn mul_up(a: CoreDy, b: CoreDy) -> (out: Option<CoreDy>)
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

// Use the actual (bounded) operand on the variable side, the ideal on
// the constant side. Like kinds require the product of the two errors.
spec fn weight(v: Float) -> real {
    if v.ideal.variable is Some {
        real_dy(v.bound)
    } else {
        abs(real_dy(v.ideal.bias))
    }
}

fn weighted(v: Float, error: CoreDy) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> real_dy(out->Some_0) >= weight(v) * real_dy(error),
{
    if error.m == 0 {
        proof {
            lemma_zero(error);
        }
        return Some(error);
    }
    let w = if v.ideal.variable.is_some() {
        v.bound
    } else {
        magnitude(v.ideal.bias)?
    };
    mul_up(w, error)
}

spec fn propagated(a: Float, b: Float, c: Float) -> real {
    let cross = if (a.ideal.variable is Some) == (b.ideal.variable is Some) {
        real_dy(a.error) * real_dy(b.error)
    } else {
        0real
    };
    weight(a) * real_dy(b.error) + weight(b) * real_dy(a.error) + cross + real_dy(c.error)
}

fn propagation(a: Float, b: Float, c: Float) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> real_dy(out->Some_0) >= propagated(a, b, c),
{
    let ab = weighted(a, b.error)?;
    let ba = weighted(b, a.error)?;
    let mut p = add_up(ab, ba)?;
    if a.ideal.variable.is_some() == b.ideal.variable.is_some() {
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
        models(a, at, i, Some(Cut::point(affine::eval(a.ideal, at)))),
        models(b, at, j, Some(Cut::point(affine::eval(b.ideal, at)))),
        models(c, at, k, Some(Cut::point(affine::eval(c.ideal, at)))),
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
    if a.ideal.variable is Some && b.ideal.variable is Some {
        let wa = real_dy(a.bound);
        let wb = real_dy(b.bound);
        lemma_product(x, y, u, v, ex, ey, wa);
        assert(abs(y) * ex <= wb * ex + ex * ey) by (nonlinear_arith)
            requires
                abs(y) <= wb + ey,
                ex >= 0real,
        ;
    } else if b.ideal.variable is Some {
        lemma_product(y, x, v, u, ey, ex, real_dy(b.bound));
        assert(u * v == v * u && x * y == y * x) by (nonlinear_arith);
    } else if a.ideal.variable is Some {
        lemma_product(x, y, u, v, ex, ey, real_dy(a.bound));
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

// A failed trial does not disqualify an independent scale certificate.
fn trial_bound(d: Option<CoreDy>, p: CoreDy) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> d is Some && 0real <= real_dy(out->Some_0) < two(103) && real_dy(d->Some_0)
            + real_dy(p) <= real_dy(out->Some_0),
{
    let radius = add_up(d?, p)?;
    if admissible_radius(radius) {
        Some(radius)
    } else {
        None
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
        models(a, at, i, Some(Cut::point(affine::eval(a.ideal, at)))) && models(
            b,
            at,
            j,
            Some(Cut::point(affine::eval(b.ideal, at))),
        ) && models(c, at, k, Some(Cut::point(affine::eval(c.ideal, at)))) ==> {
            let result = fma_rn_f32(arch, i, j, k);
            &&& exists|word: int| result.allows(word)
            &&& forall|word: int| #[trigger]
                result.allows(word) ==> models(
                    r,
                    at,
                    word,
                    Some(Cut::point(affine::eval(r.ideal, at))),
                )
        }
}

// The magnitude bound is independent of the ideal. Reuse a tighter trial
// when cancellation makes it informative, including on unrestricted inputs.
fn fused_bound(a: Float, b: Float, c: Float) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> real_dy(out->Some_0) >= real_dy(a.bound) * real_dy(b.bound) + real_dy(
            c.bound,
        ),
{
    add_up(mul_up(a.bound, b.bound)?, c.bound)
}

proof fn lemma_fused(u: real, v: real, w: real, a: real, b: real, c: real)
    requires
        abs(u) <= a,
        abs(v) <= b,
        abs(w) <= c,
    ensures
        abs(u * v + w) <= a * b + c,
{
    assert(abs(u * v + w) <= a * b + c) by (nonlinear_arith)
        requires
            abs(u) <= a,
            abs(v) <= b,
            abs(w) <= c,
    ;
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
    let distance = smaller(smaller(da, db), dc);
    let trial_radius = trial_bound(distance, p);
    let fused_size = fused_bound(a, b, c);
    let relative = match fused_size {
        Some(b) => fma_radius(b),
        None => None,
    };
    let radius = smaller(trial_radius, relative)?;
    let full = power_of_two(128);
    let bound = match fused_size {
        Some(b) => match add_up(b, radius) {
            Some(z) => if exact::cmp(z, full) < 0 {
                z
            } else {
                full
            },
            None => full,
        },
        None => full,
    };
    let r = Float { ideal, error: add_up(radius, p)?, bound };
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
            models(a, at, i, Some(Cut::point(affine::eval(a.ideal, at)))) && models(
                b,
                at,
                j,
                Some(Cut::point(affine::eval(b.ideal, at))),
            ) && models(c, at, k, Some(Cut::point(affine::eval(c.ideal, at)))) implies {
            let result = fma_rn_f32(arch, i, j, k);
            &&& exists|word: int| result.allows(word)
            &&& forall|word: int| #[trigger]
                result.allows(word) ==> models(
                    r,
                    at,
                    word,
                    Some(Cut::point(affine::eval(r.ideal, at))),
                )
        } by {
            let t = Storage::F32;
            let x = affine::eval(ideal, at);
            let fused = t.decode(i) * t.decode(j) + t.decode(k);
            lemma_fused(
                t.decode(i),
                t.decode(j),
                t.decode(k),
                real_dy(a.bound),
                real_dy(b.bound),
                real_dy(c.bound),
            );
            lemma_propagation(a, b, c, at, i, j, k);
            assert(abs(fused - x) <= real_dy(p));
            let word = if trial_radius == Some(radius) {
                let d = distance->Some_0;
                let trial = if da == Some(d) {
                    i
                } else if db == Some(d) {
                    j
                } else {
                    k
                };
                assert(abs(x - t.decode(trial)) <= real_dy(d));
                lemma_fma_trial_radius(arch, i, j, k, trial, real_dy(radius))
            } else {
                lemma_fma_radius(arch, i, j, k, real_dy(fused_size->Some_0), real_dy(radius))
            };
            assert(fma_rn_f32(arch, i, j, k).allows(word));
            assert forall|y: int| #[trigger] fma_rn_f32(arch, i, j, k).allows(y) implies models(
                r,
                at,
                y,
                Some(Cut::point(affine::eval(r.ideal, at))),
            ) by {
                assert(t.finite(y) && abs(t.decode(y) - fused) <= real_dy(radius));
                lemma_f32_range(y);
                assert(abs(t.decode(y)) <= real_dy(bound));
            }
        }
        assert(fma_correct(a, b, c, r));
    }
    Some(r)
}

// Widening preserves the value, but only every 65536th F32 code is reachable.
pub(in crate::scalar) proof fn lemma_bf16_range(bits: int)
    requires
        Storage::Bf16.finite(bits),
    ensures
        abs(Storage::Bf16.decode(bits)) <= two(128) - 2real * two(119),
{
    let wide = lemma_widen_value(bits);
    lemma_layout(wide);
    let last = if wide >= 0x80000000 {
        0xff7f0000int
    } else {
        0x7f7f0000
    };
    lemma_layout(last);
    assert(wide <= last);
    if wide < last {
        lemma_f32_magnitude_order(wide, last);
    }
    reveal(vstd::arithmetic::power::pow);
    assert(abs(Storage::F32.decode(0x7f7f0000)) == two(128) - 2real * two(119) && abs(
        Storage::F32.decode(0xff7f0000),
    ) == two(128) - 2real * two(119)) by (compute);
}

/// The total error (including inherited error) must fit the absolute budget
/// and stay strictly below the gap from the largest finite code to overflow.
pub fn eligible(v: Float, d: Storage, abs_tol: CoreDy) -> (ok: bool)
    ensures
        ok <==> 0real <= real_dy(v.error) <= real_dy(abs_tol) && match d {
            Storage::F32 => real_dy(v.error) < two(103),
            Storage::Bf16 => real_dy(v.error) < two(119),
            _ => false,
        },
        ok ==> forall|at: spec_fn(Cell) -> real, bits: int, ideal: Option<Cut>| #[trigger]
            stored(v, at, d, bits, ideal) ==> d.castable(affine::eval(v.ideal, at)) && abs(
                d.decode(bits) - affine::eval(v.ideal, at),
            ) <= real_dy(abs_tol),
{
    let gap = match d {
        Storage::F32 => power_of_two(103),
        Storage::Bf16 => power_of_two(119),
        _ => return false,
    };
    proof {
        lemma_dy_nonneg_iff(v.error);
        lemma_rat_abs(rat_zero());
        lemma_rat_compare(rat_zero(), dy_to_rat(v.error));
    }
    if v.error.m < 0 || exact::cmp(v.error, gap) >= 0 || exact::cmp(v.error, abs_tol) > 0 {
        return false;
    }
    proof {
        assert forall|at: spec_fn(Cell) -> real, bits: int, ideal: Option<Cut>| #[trigger]
            stored(v, at, d, bits, ideal) implies d.castable(affine::eval(v.ideal, at)) by {
            if d == Storage::F32 {
                lemma_f32_range(bits);
                lemma_scale(103);
            } else {
                lemma_bf16_range(bits);
            }
        }
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn x() -> Float {
        input(
            Cell {
                buffer: 1,
                index: 0,
            },
            None,
        )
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
            assert!(eligible(r, Storage::F32, half));
            assert!(!eligible(r, Storage::F32, CoreDy { m: 1, e: -25 }));
        }
    }

    #[test]
    fn signed_zero_and_negative_multiplier() {
        let neg_zero = imm(0x80000000);
        let r = fma(neg_zero, x(), neg_zero).unwrap();
        assert!(affine::equivalent(r.ideal, imm(0).ideal));
        assert!(eligible(r, Storage::F32, core_dy_zero()));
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
    fn products_need_actual_operand_bounds_and_keep_their_realization_error() {
        let lo = CoreDy { m: -1, e: 0 };
        let hi = CoreDy { m: 1, e: 0 };
        let range = Some(CoreValueRange { lo, hi });
        let a = input(
            Cell {
                buffer: 0,
                index: 7,
            },
            range,
        );
        let b = input(
            Cell {
                buffer: 1,
                index: 4,
            },
            range,
        );
        let zero = imm(0);
        let p = fma(a, b, zero).unwrap();
        assert_eq!(exact::cmp(p.error, CoreDy { m: 1, e: -24 }), 0);
        assert_eq!(
            exact::cmp(
                p.bound,
                CoreDy {
                    m: 16777217,
                    e: -24
                }
            ),
            0
        );
        assert!(!eligible(p, Storage::F32, CoreDy { m: 1, e: -25 }));
        assert!(fma(p, b, zero).is_none());
        assert!(fma(x(), b, zero).is_none());
        let ex = CoreDy { m: 1, e: -20 };
        let noisy = fma(Float { error: ex, ..a }, Float { error: ex, ..b }, zero).unwrap();
        // Both realized operands can be one, with both ideal inputs at 1+ex.
        assert!(exact::cmp(noisy.error, CoreDy { m: 2097153, e: -40 }) >= 0);
        let narrow = input(
            Cell {
                buffer: 2,
                index: 5,
            },
            Some(CoreValueRange {
                lo: CoreDy { m: -3, e: -4 },
                hi: CoreDy { m: 1, e: -4 },
            }),
        );
        assert_eq!(exact::cmp(narrow.bound, CoreDy { m: 3, e: -4 }), 0);
        // Zero is an exact trial word for the product of two known minimum
        // subnormals. For two variable inputs only the cell bound applies.
        let tiny = imm(1);
        assert_eq!(
            exact::cmp(
                fma(tiny, tiny, zero).unwrap().error,
                CoreDy { m: 1, e: -298 }
            ),
            0
        );
        let bounded = input(
            Cell {
                buffer: 0,
                index: 0,
            },
            Some(CoreValueRange {
                lo: core_dy_zero(),
                hi: CoreDy { m: 1, e: -149 },
            }),
        );
        assert_eq!(
            exact::cmp(
                fma(bounded, bounded, zero).unwrap().error,
                CoreDy { m: 1, e: -149 }
            ),
            0
        );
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
