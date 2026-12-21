//! Error propagation for a weighted component, the mass and a pairwise sum.
use super::distance::*;
use super::estimate::*;
use super::number::*;
use crate::model_proofs::hardware_rounding::{binary::*, rounding::*};
use verimath_check::model_proofs::rounding::*;
use verimath_model::number::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

proof fn limits()
    ensures
        7600real < two(128) - two(103),
        two(-149) < 1real / 2048real,
{
    reveal(vstd::arithmetic::power::pow);
    assert(7600real < two(128) - two(103) && two(-149) < 1real / 2048real) by (compute);
}

/// A common increment bound for the numerator and denominator.
pub open spec fn drift(i: int) -> real {
    (i as real) / 896real + (i as real) / 2048real
}

pub proof fn add(arch: TargetArch, a: Float, b: Float, e: real, h: real) -> (y: Float)
    requires
        a.tracks(e),
        b.tracks(h),
        abs(val(a.bits)) <= 5000real,
        abs(val(b.bits)) <= 2500real,
    ensures
        add_rn_f32(arch, a.bits, b.bits) == ScalarResult::Finite(set![y.bits]),
        add_rn_f32(arch, a.bits, b.bits).allows(y.bits),
        y.ideal == a.ideal.add(b.ideal),
        y.tracks(e + h + 1real / 2048real),
{
    limits();
    let t = Storage::F32;
    let z = lemma_add_singleton(arch, a.bits, b.bits);
    lemma_cell_error(
        z,
        rat_add(binary_value(t, a.bits), binary_value(t, b.bits)),
        a.bits >= t.sign_bit() && b.bits >= t.sign_bit(),
    );
    let x = val(a.bits);
    let u = val(b.bits);
    plus(pt(x), a.ideal, pt(u), b.ideal, e, h);
    lemma_add_points(x, u);
    native(val(z), x + u, 1real / 2048real);
    let ideal = a.ideal.add(b.ideal);
    chain(pt(val(z)), pt(x + u), ideal, 1real / 2048real, e + h);
    fp(z, ideal)
}

pub proof fn product(arch: TargetArch, w: Float, x: int) -> (y: Float)
    requires
        w.tracks(1real / 16000real),
        0real <= val(w.bits) <= 1real + 1real / 1048576real,
        Storage::F32.finite(x),
        abs(val(x)) <= 2304real,
    ensures
        mul_rn_f32(arch, w.bits, x) == ScalarResult::Finite(set![y.bits]),
        mul_rn_f32(arch, w.bits, x).allows(y.bits),
        y.ideal == w.ideal.mul(pt(val(x))),
        y.tracks(2304real / 16000real + 1real / 2048real),
        abs(val(y.bits)) <= 2400real,
{
    limits();
    let t = Storage::F32;
    let a = val(w.bits);
    let b = val(x);
    assert(-2305real <= a * b <= 2305real) by (nonlinear_arith)
        requires
            0real <= a <= 1real + 1real / 1048576real,
            -2304real <= b <= 2304real,
    ;
    let z = lemma_mul_singleton(arch, w.bits, x);
    lemma_cell_error(
        z,
        rat_mul(binary_value(t, w.bits), binary_value(t, x)),
        (w.bits >= t.sign_bit()) != (x >= t.sign_bit()),
    );
    let ideal = w.ideal.mul(pt(b));
    native(val(z), a * b, 1real / 2048real);
    native(b, b, 2304real);
    scale_error(pt(a), w.ideal, 1real / 16000real, pt(b), 2304real);
    lemma_mul_points(a, b);
    chain(pt(val(z)), pt(a * b), ideal, 1real / 2048real, 2304real / 16000real);
    fp(z, ideal)
}

pub proof fn pair_sum(arch: TargetArch, x: Float, y: Float) -> (z: Float)
    requires
        x.tracks(2304real / 16000real + 1real / 2048real),
        y.tracks(2304real / 16000real + 1real / 2048real),
        abs(val(x.bits)) <= 2400real,
        abs(val(y.bits)) <= 2400real,
    ensures
        add_rn_f32(arch, x.bits, y.bits) == ScalarResult::Finite(set![z.bits]),
        add_rn_f32(arch, x.bits, y.bits).allows(z.bits),
        z.ideal == x.ideal.add(y.ideal),
        z.tracks(3real / 10real),
{
    let e = 2304real / 16000real + 1real / 2048real;
    let z = add(arch, x, y, e, e);
    enlarge(pt(val(z.bits)), z.ideal, e + e + 1real / 2048real, 3real / 10real);
    z
}

pub proof fn accumulate(arch: TargetArch, w: Float, v: int, acc: Float, k: int) -> (z: Float)
    requires
        w.tracks(1real / 896real),
        0real <= val(w.bits) <= 2real,
        Storage::F32.finite(v),
        abs(val(v)) <= 1real,
        acc.tracks(drift(k)),
        abs(val(acc.bits)) <= 5000real,
    ensures
        forall|q: int| #[trigger] fma_rn_f32(arch, w.bits, v, acc.bits).allows(q) ==> q == z.bits,
        fma_rn_f32(arch, w.bits, v, acc.bits).allows(z.bits),
        z.ideal == acc.ideal.add(w.ideal.mul(pt(val(v)))),
        z.tracks(drift(k + 1)),
{
    limits();
    let t = Storage::F32;
    let a = val(w.bits);
    let b = val(v);
    let c = val(acc.bits);
    assert(-2real <= a * b <= 2real) by (nonlinear_arith)
        requires
            0real <= a <= 2real,
            -1real <= b <= 1real,
    ;
    lemma_fma_exact(w.bits, v, acc.bits);
    let z = lemma_fma_singleton(arch, w.bits, v, acc.bits);
    lemma_cell_error(
        z,
        rounding::fma_exact(w.bits, v, acc.bits),
        ((w.bits >= t.sign_bit()) != (v >= t.sign_bit())) && acc.bits >= t.sign_bit(),
    );
    let prod = w.ideal.mul(pt(b));
    let ideal = acc.ideal.add(prod);
    native(b, b, 1real);
    native(val(z), a * b + c, 1real / 2048real);
    scale_error(pt(a), w.ideal, 1real / 896real, pt(b), 1real);
    lemma_mul_points(a, b);
    plus(pt(c), acc.ideal, pt(a * b), prod, drift(k), 1real / 896real);
    lemma_add_points(c, a * b);
    lemma_add(acc.ideal, prod);
    chain(pt(val(z)), pt(a * b + c), ideal, 1real / 2048real, drift(k) + 1real / 896real);
    fp(z, ideal)
}

} // verus!
