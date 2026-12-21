//! Select the orientation, evaluate the two products and perform the
//! fused final projection on both realized words and exact values.
use super::super::code::Op;
use super::super::float::*;
use super::super::rounding::*;
use super::super::trace::*;
use super::geometry::*;
use super::mapping::*;
use super::reference::*;
use super::tensors::*;
use super::values::*;
use super::*;
use verikernel_model::launch::CmpOp;
use verimath_check::model_proofs::analysis::{addition::*, ring::*};

verus! {

proof fn choose_sign(a: Run, negative: bool) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Choose(4, 3212836864, 4, 3)),
        a.f(4, 1065353216),
        a.v().regs.get(4) == None,
        3 < a.s().p.len(),
        a.s().p[3] == Some(negative),
    ensures
        b.after(a, 1),
        b.ev() == a.ev(),
        b.v() == write_ideal_reg(a.v(), RegF32 { id: 4 }, None),
        b.s() == spec_with_pc(
            spec_set_f(
                a.s(),
                4,
                if negative {
                    3212836864int
                } else {
                    1065353216int
                },
            ),
            a.pc() + 1,
        ),
        loaded(
            b,
            4,
            if negative {
                -1real
            } else {
                1real
            },
        ),
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(3212836864) && value(3212836864) == -1real) by (compute);
    assert(Storage::F32.finite(1065353216) && value(1065353216) == 1real) by (compute);
    let w = if negative {
        3212836864int
    } else {
        1065353216int
    };
    let s = spec_with_pc(spec_set_f(a.s(), 4, w), a.pc() + 1);
    commit(a, s, write_ideal_reg(a.v(), RegF32 { id: 4 }, None), a.ev())
}

proof fn orient(h: Grid, t: int, a: Run) -> (b: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
        channel(h, t, a),
        a.pc() == 37,
        position(t)[3] < 128,
    ensures
        channel(h, t, b),
        b.pc() == 54,
        loaded(b, 1, other(h, position(t))),
        loaded(b, 2, cosine(h, position(t))),
        loaded(b, 3, sine(h, position(t))),
        loaded(b, 4, sign(position(t))),
{
    hide(Op::line);
    hide(tensors::formula);
    hide(Storage::decode);
    let a = factors(h, t, a);
    let a = control::limit(a, 3, CmpOp::Lt, 3, 64);
    assert(Storage::F32.finite(1065353216)) by (compute);
    let a = float::constant(a, 4, 1065353216);
    choose_sign(a, position(t)[3] < 64)
}

#[verifier::rlimit(30)]
pub proof fn rotate(h: Grid, t: int, a: Run) -> (b: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
        channel(h, t, a),
        a.pc() == 37,
        position(t)[3] < 128,
        slot(position(t)) == target(h),
    ensures
        b.valid(),
        b.src == a.src,
        b.pc() == 57,
        lane::clean(h, t, b),
        b.d(8, h.addr(h.pos(position(t)))),
        b.f(2, b.bits(2)),
        correct(&h.s, &h.inp, position(t), b.bits(2), b.v().regs.get(2)),
{
    hide(Op::line);
    hide(tensors::formula);
    hide(Storage::decode);
    hide(correct);
    let a = orient(h, t, a);
    locate(h, t);
    let p = position(t);
    inputs(h, p);
    let x = first(h, p);
    let y = other(h, p);
    let c = cosine(h, p);
    let s = sine(h, p);
    error::unit(sign(p), s);
    error::unit(x, c);
    lemma_mul_points(sign(p), s);
    lemma_mul_points(x, c);
    let a = float::product(a, 3, 4, 3);
    let a = float::product(a, 2, 0, 2);
    let v = factor(h, p);
    let u = direct(h, p);
    let b = a.bits(3);
    let d = a.bits(2);
    error::fused(y, v, u, b, d);
    lemma_mul_points(y, v);
    lemma_add_points(y * v, u);
    let a = float::fma(a, 2, 1, 3, 2);
    assert(a.v().regs.get(2) == Some(Cut::point(rotated(h, p))));
    error::bound(y, v, u, b, d, a.bits(2));
    reference::result(h, p, a.bits(2));
    a
}

} // verus!
