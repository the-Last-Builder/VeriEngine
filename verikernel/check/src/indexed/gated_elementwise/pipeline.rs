//! Execute the fused gate after the two BF16 loads. Only the final result
//! crosses the BF16 rounding boundary.
use super::super::{code::Op, float::*, rounding::*, trace::*};
use super::activation::*;
use super::execution::*;
use super::reference::*;
use super::*;
use verikernel_model::hardware::scalar::packed;
use verimath_check::model_proofs::analysis::{addition::*, cut::*, exponential::*, ring::*};

verus! {

pub open spec fn ready(h: Grid, t: int, a: Run, pc: nat) -> bool {
    &&& a.valid() && a.src == initial(h, t) && a.pc() == pc && lane::clean(h, t, a)
    &&& a.d(2, h.addr(h.pos(position(t)))) && a.s().h.len() > 0
    &&& a.s().f.len() >= 5
    &&& operand(a, 1) && real_at(a, 1) == data(h, position(t), 1)
    &&& exact_at(a, 1) == Cut::point(real_at(a, 1))
}

pub open spec fn split(a: Run, x: real) -> bool {
    &&& operand(a, 2) && real_at(a, 2) == max(x, 0real) && exact_at(a, 2) == Cut::point(
        max(x, 0real),
    )
    &&& operand(a, 0) && exact_at(a, 0) == Cut::point(-abs(x))
    &&& rounded(a.bits(0), -abs(x)) && real_at(a, 0) <= 0real
}

proof fn parts(h: Grid, t: int, a: Run, x: real) -> (b: Run)
    requires
        setup(h),
        ready(h, t, a, 14),
        operand(a, 0),
        real_at(a, 0) == x,
        exact_at(a, 0) == Cut::point(x),
        -1real <= x <= 1real,
    ensures
        ready(h, t, b, 18),
        split(b, x),
{
    hide(Op::line);
    hide(tensors);
    domain::zero(Storage::F32);
    let a = constant(a, 2, 0);
    let a = maximum(a, 2, 0, 2);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0xc0000000) && value(0xc0000000) == -2real) by (compute);
    let a = constant(a, 3, 0xc0000000);
    let m = max(x, 0real);
    assert(m * (-2real) + x == -abs(x));
    budget::small(-abs(x));
    let b = float::fma(a, 0, 2, 3, 0);
    lemma_mul_points(m, -2real);
    lemma_add_points(m * (-2real), x);
    b
}

proof fn exponent(h: Grid, t: int, a: Run, x: real) -> (b: Run)
    requires
        setup(h),
        ready(h, t, a, 18),
        split(a, x),
        -1real <= x <= 1real,
    ensures
        ready(h, t, b, 20),
        split(b, x),
        operand(b, 3),
        exact_at(b, 3) == Cut::point(-abs(x)).exp(),
        exponential::bounded(-abs(x), b.bits(3)),
{
    hide(Op::line);
    hide(tensors);
    let a = scalar::scale(a, -abs(x));
    scalar::exponent(a, -abs(x))
}

proof fn weight(h: Grid, t: int, a: Run, x: real) -> (b: Run)
    requires
        setup(h),
        ready(h, t, a, 20),
        split(a, x),
        operand(a, 3),
        exact_at(a, 3) == Cut::point(-abs(x)).exp(),
        exponential::bounded(-abs(x), a.bits(3)),
    ensures
        ready(h, t, b, 24),
        split(b, x),
        operand(b, 4),
        exact_at(b, 4) == ratio(Cut::point(-abs(x)).exp()),
        error::ratio_bound(-abs(x), real_at(b, 4)),
{
    hide(Op::line);
    hide(tensors);
    hide(Cut::wf);
    hide(Cut::le);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3f800000) && value(0x3f800000) == 1real) by (compute);
    let w = a.bits(3);
    let y = real_at(a, 3);
    let e = Cut::point(-abs(x)).exp();
    lemma_point(-abs(x));
    lemma_exp(Cut::point(-abs(x)));
    let a = constant(a, 4, 0x3f800000);
    budget::small(y + 1real);
    let a = float::add(a, 4, 3, 4);
    let d = a.bits(4);
    let a = scalar::invert(a, e);
    let r = a.bits(4);
    let b = float::product(a, 4, 3, 4);
    reciprocal::result(w, d, r, b.bits(4));
    factor::bracket(e, y, real_at(b, 4));
    b
}

pub proof fn evaluate(h: Grid, t: int, a: Run) -> (b: Run)
    requires
        setup(h),
        ready(h, t, a, 14),
        operand(a, 0),
        real_at(a, 0) == data(h, position(t), 0),
        exact_at(a, 0) == Cut::point(real_at(a, 0)),
        -1real <= real_at(a, 0) <= 1real,
        -1real <= real_at(a, 1) <= 1real,
    ensures
        ready(h, t, b, 26),
        operand(b, 0),
        exact_at(b, 0) == output_value(h, position(t)).x,
        error::accurate(data(h, position(t), 0), data(h, position(t), 1), b.bits(0)),
        packed::castable(b.bits(0)),
{
    hide(Op::line);
    hide(tensors);
    hide(Cut::wf);
    hide(Cut::le);
    let x = real_at(a, 0);
    let v = real_at(a, 1);
    let a = parts(h, t, a, x);
    let a = exponent(h, t, a, x);
    let a = weight(h, t, a, x);
    let z = a.bits(0);
    let q = real_at(a, 4);
    error::active(x, z, q);
    let a = float::fma(a, 0, 0, 4, 2);
    let w = a.bits(0);
    error::final_product(x, z, q, w, v);
    identity(x);
    assert(exact_at(a, 0) == silu(x));
    let b = float::product(a, 0, 0, 1);
    error::result(x, z, q, w, v, b.bits(0));
    b
}

} // verus!
