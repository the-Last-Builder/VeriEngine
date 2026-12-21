//! A rounded nonpositive exponential input followed by an FMA and one
//! pointwise product. Reserve a separate allowance for the BF16 cast.
use super::super::interval::*;
use super::super::rounding::*;
use super::activation::*;
use super::projection::*;
use super::*;
use verimath_check::model_proofs::analysis::{
    addition::*, cut::*, exponential::*, limits::*, positive::*, quotient::*, ring::*,
};

use crate::model_proofs::hardware_envelope::drift;
use verikernel_model::hardware::scalar::packed;

verus! {

pub open spec fn ratio_bound(t: real, q: real) -> bool {
    &&& -1real / 100real <= q <= 3real / 5real
    &&& between(ratio(Cut::point(t).exp()), q - 1real / 400real, q + 1real / 400real)
}

pub open spec fn accurate(x: real, v: real, w: int) -> bool {
    &&& Storage::F32.finite(w)
    &&& abs(value(w)) <= 6real / 5real
    &&& between(gated(x, v).x, value(w) - 1real / 384real, value(w) + 1real / 384real)
}

pub proof fn scale(t: real, b: int)
    requires
        -1real <= t <= 0real,
        rounded(b, t),
        value(b) <= 0real,
    ensures
        Storage::F32.finite(0x3fb8aa3b),
        value(0x3fb8aa3b) == 12102203real / 8388608real,
        Storage::F32.castable(value(b) * value(0x3fb8aa3b)),
{
    drift::scale_cell();
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3fb8aa3b)) by (compute);
    budget::small(value(b) * value(0x3fb8aa3b));
}

pub proof fn argument(t: real, b: int, w: int)
    requires
        -1real <= t <= 0real,
        rounded(b, t),
        value(b) <= 0real,
        rounded(w, value(b) * value(0x3fb8aa3b)),
        value(w) <= 0real,
    ensures
        exponential::argument(t, w),
{
    scale(t, b);
    assert(abs(value(w) - t * (12102203real / 8388608real)) <= 1real / 131072real);
}

pub proof fn active(x: real, b: int, q: real)
    requires
        -1real <= x <= 1real,
        rounded(b, -abs(x)),
        ratio_bound(-abs(x), q),
    ensures
        ({
            let p = max(x, 0real);
            let y = value(b) * q + p;
            &&& Storage::F32.castable(y)
            &&& -11real / 10real <= y <= 11real / 10real
            &&& abs(y - ((-abs(x)) * q + p)) <= 1real / 1048576real
        }),
{
    hide(value);
    let t = -abs(x);
    let p = max(x, 0real);
    let y = value(b);
    assert(-1real / 1048576real <= y * q - t * q <= 1real / 1048576real) by (nonlinear_arith)
        requires
            -1real <= q <= 1real,
            -1real / 1048576real <= y - t <= 1real / 1048576real,
    ;
    assert(-102real / 100real <= t * q + p <= 102real / 100real) by (nonlinear_arith)
        requires
            -1real / 100real <= q <= 3real / 5real,
            -1real <= t <= 0real,
            p == 0real || p == -t,
    ;
    budget::small(y * q + p);
}

pub proof fn final_product(x: real, b: int, q: real, a: int, v: real)
    requires
        -1real <= x <= 1real,
        rounded(b, -abs(x)),
        ratio_bound(-abs(x), q),
        rounded(a, value(b) * q + max(x, 0real)),
        -1real <= v <= 1real,
    ensures
        ({
            let c = ((-abs(x)) * q + max(x, 0real)) * v;
            &&& Storage::F32.castable(value(a) * v)
            &&& -23real / 20real <= value(a) * v <= 23real / 20real
            &&& abs(value(a) * v - c) <= 1real / 65536real
        }),
{
    hide(value);
    active(x, b, q);
    let c = (-abs(x)) * q + max(x, 0real);
    let u = value(a);
    assert(-23real / 20real <= u * v <= 23real / 20real && -1real / 65536real <= u * v - c * v
        <= 1real / 65536real) by (nonlinear_arith)
        requires
            -1real <= v <= 1real,
            -23real / 20real <= u <= 23real / 20real,
            -1real / 65536real <= u - c <= 1real / 65536real,
    ;
    budget::small(u * v);
}

pub proof fn result(x: real, b: int, q: real, a: int, v: real, w: int)
    requires
        -1real <= x <= 1real,
        rounded(b, -abs(x)),
        ratio_bound(-abs(x), q),
        rounded(a, value(b) * q + max(x, 0real)),
        -1real <= v <= 1real,
        rounded(w, value(a) * v),
    ensures
        accurate(x, v, w),
        packed::castable(w),
{
    hide(Storage::decode);
    hide(Cut::wf);
    hide(Cut::le);
    final_product(x, b, q, a, v);
    factor::apply(x, v, q);
    let e = gated(x, v).x;
    let c = ((-abs(x)) * q + max(x, 0real)) * v;
    let y = value(w);
    lemma_point_order(y - 1real / 384real, c - 1real / 400real);
    lemma_point_order(c + 1real / 400real, y + 1real / 384real);
    trans(Cut::point(y - 1real / 384real), Cut::point(c - 1real / 400real), e);
    trans(e, Cut::point(c + 1real / 400real), Cut::point(y + 1real / 384real));
    budget::small(y);
}

} // verus!
