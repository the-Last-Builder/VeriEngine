//! Bind the unshifted SiLU expression and discharge the output policy.
use super::super::formula::{Node::*, *};
use super::super::interval::*;
use super::super::rounding::*;
use super::projection::*;
use super::*;
use quantity::Quantity;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::{
    analysis::{addition::*, cut::*, limits::*, quotient::*, ring::*},
    opspec::quantity::*,
};
use verimath_model::opspec::BinaryOp::{Add, Div, Mul};

use verimath_model::rounding::interval::completed::codes;

verus! {

pub const LIMIT: CoreDy = CoreDy { m: 1, e: -7 };

pub open spec fn tensors(s: &OpSpec) -> bool {
    let x = &s.domain.buffers@[0];
    let y = &s.domain.buffers@[1];
    let z = &s.domain.buffers@[2];
    &&& s.domain.buffers@.len() == 3
    &&& x.dtype is Bf16 && matrix(x, 0, 12288) && domain::bounded(x, -1, 1)
    &&& y.dtype is Bf16 && matrix(y, 0, 12288) && domain::bounded(y, -1, 1)
    &&& z.dtype is Bf16 && matrix(z, 0, 12288)
    &&& access_at(s, 2) == Some(Access::Out)
    &&& budget::policy(s, 2, LIMIT, budget::ZERO)
    &&& root(s, 2, 18)
    &&& matrix::pointwise(s, 0, 0) && matrix::pointwise(s, 6, 1)
    &&& has(s, 13, Literal(1, 0))
    &&& has(s, 14, Neg(5))
    &&& has(s, 15, Exp(14))
    &&& has(s, 16, Binary(Add, 15, 13))
    &&& has(s, 17, Binary(Div, 5, 16))
    &&& has(s, 18, Binary(Mul, 17, 11))
}

pub fn recognize(s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> tensors(s),
{
    if s.domain.buffers.len() != 3 || s.effects.access.len() != 3
        || !matches!(s.effects.access[2],Access::Out) || !budget::check(s, 2, LIMIT, budget::ZERO) {
        return false;
    }
    let x = &s.domain.buffers[0];
    let y = &s.domain.buffers[1];
    let z = &s.domain.buffers[2];
    matches!(x.dtype,Storage::Bf16) && check_matrix(x, 0, 12288) && domain::range(x, -1, 1)
        && matches!(y.dtype,Storage::Bf16) && check_matrix(y, 0, 12288) && domain::range(y, -1, 1)
        && matches!(z.dtype,Storage::Bf16) && check_matrix(z, 0, 12288) && output(s, 2, 18)
        && matrix::matches(s, 0, 0) && matrix::matches(s, 6, 1) && check(s, 13, Literal(1, 0))
        && check(s, 14, Neg(5)) && check(s, 15, Exp(14)) && check(s, 16, Binary(Add, 15, 13))
        && check(s, 17, Binary(Div, 5, 16)) && check(s, 18, Binary(Mul, 17, 11))
}

pub open spec fn data(h: Grid, p: Shape, b: u32) -> real {
    Storage::Bf16.decode(h.old(Location { b, p }))
}

pub proof fn inputs(h: Grid, p: Shape)
    requires
        h.bound(),
        tensors(&h.s),
        h.output(p),
    ensures
        p.len() == 2,
        h.valid(Location { b: 0, p }),
        h.valid(Location { b: 1, p }),
        -1real <= data(h, p, 0) <= 1real,
        -1real <= data(h, p, 1) <= 1real,
        flat(h, Location { b: 0, p }) == flat(h, h.pos(p)),
        flat(h, Location { b: 1, p }) == flat(h, h.pos(p)),
{
    rows(h, 0, 0, 12288);
    rows(h, 1, 0, 12288);
    rows(h, 2, 0, 12288);
    assert(h.out() == 2);
    assert(access_at(&h.s, 0) == Some(Access::In));
    assert(access_at(&h.s, 1) == Some(Access::In));
    domain::read(h, Location { b: 0, p }, -1, 1);
    domain::read(h, Location { b: 1, p }, -1, 1);
}

pub open spec fn output_value(h: Grid, p: Shape) -> Quantity {
    gated(data(h, p, 0), data(h, p, 1))
}

proof fn evaluate(h: Grid, p: Shape)
    requires
        h.bound(),
        tensors(&h.s),
        h.output(p),
    ensures
        output_value(h, p).valid(),
        eval_expr(&h.s, &h.inp, p, Seq::empty(), &h.s.math.outputs@[0].body) == output_value(
            h,
            p,
        ).value(),
{
    hide(eval_binary);
    hide(eval_unary);
    hide(Storage::decode);
    let e = evaluation(h, p);
    inputs(h, p);
    assert(access_at(&h.s, 0) == Some(Access::In));
    assert(access_at(&h.s, 1) == Some(Access::In));
    matrix::evaluate(e, 0, 0);
    matrix::evaluate(e, 6, 1);
    literal(e, 13, 1, 0);
    domain::integer_range(CoreValueRange { lo: budget::ZERO, hi: CoreDy { m: 1, e: 0 } });
    lookup(e, 14, Neg(5));
    lookup(e, 15, Exp(14));
    assert(e.node(14) == eval_unary(UnaryOp::Neg, e.node(5)));
    assert(e.node(15) == eval_unary(UnaryOp::Exp, e.node(14)));
    binary(e, 16, Add, 15, 13);
    binary(e, 17, Div, 5, 16);
    binary(e, 18, Mul, 17, 11);
    reveal(eval_binary);
    projection::result(data(h, p, 0), data(h, p, 1));
}

pub open spec fn policy() -> TolerancePolicy {
    TolerancePolicy::Bounded { abs_tol: LIMIT, rel_tol: budget::ZERO, scale: ToleranceScale::Exact }
}

proof fn within(q: Quantity, y: real, c: real)
    requires
        q.valid(),
        between(q.x, c - 1real / 384real, c + 1real / 384real),
        abs(c) <= 6real / 5real,
        abs(y - c) <= 1real / 200real,
    ensures
        q.within(&policy(), y),
        codes::castable(Storage::Bf16, q.x),
{
    hide(Cut::le);
    hide(Cut::wf);
    hide(Quantity::within);
    difference(q.x, c, 1real / 384real, y);
    budget::zero();
    lemma_dy_scale(LIMIT);
    reveal(vstd::arithmetic::power::pow);
    assert(two(-7) == 1real / 128real) by (compute);
    lemma_point_order(abs(y - c) + 1real / 384real, real_dy(LIMIT));
    trans(
        Cut::point(y).sub(q.x).abs(),
        Cut::point(abs(y - c) + 1real / 384real),
        Cut::point(real_dy(LIMIT)),
    );
    lemma_abs(q.x);
    lemma_point(real_dy(LIMIT));
    lemma_point(0real);
    lemma_mul(q.x.abs(), Cut::point(0real));
    lemma_mul_zero(q.x.abs());
    lemma_add_zero(Cut::point(real_dy(LIMIT)));
    reveal(Quantity::within);
    assert(q.within(&policy(), y));
    completed::cast(q.x, c - 1real / 384real, c + 1real / 384real);
}

pub proof fn result(h: Grid, p: Shape, w: int, y: int, arch: TargetArch)
    requires
        h.bound(),
        tensors(&h.s),
        h.output(p),
        error::accurate(data(h, p, 0), data(h, p, 1), y),
        verikernel_model::hardware::scalar::packed::rounded(arch, y, w),
    ensures
        correct(&h.s, &h.inp, p, w, Some(output_value(h, p).x)),
{
    hide(eval_expr);
    hide(Storage::decode);
    hide(Cut::wf);
    hide(Cut::le);
    hide(Quantity::within);
    evaluate(h, p);
    let q = output_value(h, p);
    bf16(arch, y, w);
    within(q, Storage::Bf16.decode(w), value(y));
    let pol = resolved_policy(&h.s, h.out() as int)->Some_0;
    completed::apply(q, Storage::Bf16.decode(w), LIMIT, budget::ZERO, pol);
    lemma_value(q);
}

} // verus!
