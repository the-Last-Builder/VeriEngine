//! Bound ex2 after the rounded change of base, including a flushed input.
//! The ideal exponential on the right is independent of the physical word.
use super::super::interval::*;
use super::super::rounding::*;
use super::*;
use verimath_check::model_proofs::analysis::{
    addition::*, cut::*, exponential::*, limits::*, positive::*, quotient::*, ring::*,
};

use crate::model_proofs::hardware_envelope::{drift, weight_precision};
use verikernel_model::hardware::scalar::{envelope::*, *};
use verimath_check::model_proofs::analysis::variation::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::number::*;
use verimath_model::rounding::*;

verus! {

proof fn from_distance(x: Cut, y: real, d: real)
    requires
        x.wf(),
        0real <= d,
        x.sub(Cut::point(y)).abs().le(Cut::point(d)),
    ensures
        between(x, y - d, y + d),
{
    hide(Cut::le);
    hide(Cut::wf);
    let v = Cut::point(y);
    let u = x.sub(v);
    lemma_point(y);
    lemma_sub(x, v);
    lemma_abs(u);
    lemma_point_order(-d, 0real);
    if u.nonnegative() {
        trans(Cut::point(-d), Cut::point(0real), u);
    } else {
        neg(u.abs(), 0real, d);
        lemma_neg(u);
        lemma_point_order(0real, d);
        trans(u, Cut::point(0real), Cut::point(d));
    }
    shift(u, -d, d, y);
}

pub open spec fn argument(t: real, a: int) -> bool {
    &&& -1real <= t <= 0real
    &&& Storage::F32.finite(a) && value(a) <= 0real
    &&& abs(value(a) - t * (12102203real / 8388608real)) <= 1real / 131072real
}

pub open spec fn bounded(t: real, w: int) -> bool {
    let y = value(w);
    &&& Storage::F32.finite(w) && 0real <= y <= 129real / 128real
    &&& between(Cut::point(t).exp(), y - 1real / 480real, y + 1real / 480real)
}

proof fn change_base(t: real, a: int)
    requires
        argument(t, a),
    ensures
        flushed(a).num <= 0,
        between(
            Cut::point(rat_real(flushed(a))).mul(Cut::point(2real).log()),
            t - 1real / 4096real,
            t + 1real / 4096real,
        ),
{
    hide(Cut::le);
    let f = flushed(a);
    drift::flush_error(a);
    lemma_binary_value(Storage::F32, a);
    assert(rat_wf(rat_zero())) by (compute);
    lemma_rat_abs(f);
    drift::change_base(rat_real(f), t);
    let q = Cut::point(rat_real(f)).mul(Cut::point(2real).log());
    lemma_endpoints(q, t - 1real / 4096real);
    lemma_endpoints(q, t + 1real / 4096real);
}

proof fn variation(z: Cut, t: real, y: real)
    requires
        between(z, t - 1real / 4096real, t + 1real / 4096real),
        between(z.exp(), y - 1real / 1000real, y + 1real / 1000real),
        0real <= y <= 129real / 128real,
    ensures
        between(Cut::point(t).exp(), y - 1real / 480real, y + 1real / 480real),
{
    hide(Cut::wf);
    hide(Cut::le);
    let x = Cut::point(t);
    lemma_point(t);
    lemma_add_points(t, -t);
    lemma_neg(x);
    lemma_add_assoc(x.neg(), x, Cut::point(-t));
    lemma_point(-t);
    lemma_point(0real);
    lemma_add(x.neg(), x);
    lemma_add(Cut::point(0real), Cut::point(-t));
    lemma_add_zero(x.neg());
    lemma_add_zero(Cut::point(-t));
    assert(x.neg() == Cut::point(-t));
    shift(z, t - 1real / 4096real, t + 1real / 4096real, -t);
    absolute(z.sub(x), 0real, 1real / 4096real);
    lemma_point_order(1real / 4096real, 1real / 2048real);
    trans(z.sub(x).abs(), Cut::point(1real / 4096real), Cut::point(1real / 2048real));
    lemma_exp_variation(z, x);
    let a = 1real - 1real / 1024real;
    let b = 1real + 1real / 1024real;
    super::interval::positive(z.exp(), y - 1real / 1000real, y + 1real / 1000real, a);
    super::interval::positive(z.exp(), y - 1real / 1000real, y + 1real / 1000real, b);
    let lo = (y - 1real / 1000real) * a;
    let hi = (y + 1real / 1000real) * b;
    assert(y - 1real / 480real <= lo && hi <= y + 1real / 480real) by (nonlinear_arith)
        requires
            0real <= y <= 129real / 128real,
            lo == (y - 1real / 1000real) * (1real - 1real / 1024real),
            hi == (y + 1real / 1000real) * (1real + 1real / 1024real),
    ;
    lemma_point_order(y - 1real / 480real, lo);
    lemma_point_order(hi, y + 1real / 480real);
    trans(Cut::point(lo), z.exp().mul(Cut::point(a)), x.exp());
    trans(x.exp(), z.exp().mul(Cut::point(b)), Cut::point(hi));
    trans(Cut::point(y - 1real / 480real), Cut::point(lo), x.exp());
    trans(x.exp(), Cut::point(hi), Cut::point(y + 1real / 480real));
}

pub proof fn result(arch: TargetArch, t: real, a: int, w: int)
    requires
        argument(t, a),
        ex2_approx_ftz_f32(arch, a).allows(w),
    ensures
        bounded(t, w),
{
    hide(Cut::wf);
    hide(Cut::le);
    change_base(t, a);
    weight_precision::lemma_precision(arch, a, w);
    let z = Cut::point(rat_real(flushed(a))).mul(Cut::point(2real).log());
    let y = value(w);
    let d = y / 1024real + 1real / 8388608real;
    lemma_point_order(d, 1real / 1000real);
    trans(z.exp().sub(Cut::point(y)).abs(), Cut::point(d), Cut::point(1real / 1000real));
    from_distance(z.exp(), y, 1real / 1000real);
    variation(z, t, y);
}

} // verus!
