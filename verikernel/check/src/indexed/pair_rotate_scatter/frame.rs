//! The expression selects the previous state outside the mapped slot.
//! Restoring a word is stronger than equality of decoded values, including
//! the case of signed zero.
use super::super::formula as expr;
use super::mapping::*;
use super::tensors::*;
use super::*;
use crate::model_proofs::effects_ownership_image::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_model::opspec::BinaryOp::{Add, Mul};

verus! {

pub proof fn tolerance()
    ensures
        real_dy(LIMIT) == 1real / 1048576real,
        real_dy(budget::ZERO) == 0real,
{
    budget::zero();
    lemma_dy_scale(LIMIT);
    reveal(vstd::arithmetic::power::pow);
    assert(two(-20) == 1real / 1048576real) by (compute);
}

pub proof fn original(h: Grid, p: Shape)
    requires
        h.bound(),
        tensors(&h.s),
        tensors::formula(&h.s),
        h.valid(h.pos(p)),
        slot(p) != target(h),
        1 <= heads(h) <= 32768,
    ensures
        correct(&h.s, &h.inp, p, h.old(h.pos(p)), None),
{
    hide(eval_node);
    hide(Storage::decode);
    tensors::shape(h, p);
    offset_of(h, p);
    condition(h, p);
    let e = expr::evaluation(h, p);
    expr::axis(e, 28, 0);
    expr::length(e, 29, 6, 1);
    expr::binary(e, 30, Mul, 28, 29);
    expr::axis(e, 31, 1);
    expr::binary(e, 32, Add, 30, 31);
    expr::length(e, 33, 6, 2);
    expr::binary(e, 34, Mul, 32, 33);
    expr::axis(e, 35, 2);
    expr::binary(e, 36, Add, 34, 35);
    assert(e.node(36) == Value::Int(column(h, p)));
    expr::length(e, 37, 6, 3);
    expr::binary(e, 38, Mul, 36, 37);
    expr::axis(e, 39, 3);
    expr::binary(e, 40, Add, 38, 39);
    expr::read(e, 41, 40, h.pos(p));
    expr::select(e, 100, 99, 98, 41);
    let w = h.old(h.pos(p));
    let x = Storage::F32.decode(w);
    assert(e.node(100) == Value::Real(exact(x)));
    tolerance();
    budget::finite(Storage::F32, w);
    budget::point(h, p, w, None, exact(x));
}

pub proof fn copied(h: Grid, p: Shape, a: trace::Run)
    requires
        h.bound(),
        tensors(&h.s),
        h.valid(h.pos(p)),
    ensures
        h.copies(store::event(h, a, p, h.old(h.pos(p)))),
{
    reveal(g::binding);
    let x = h.pos(p);
    tensors::shape(h, p);
    input(h, x);
    let b = h.addr(x);
    let m = h.mem;
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(spec_bytes_initialized(m, b, 4));
    lemma_digits(m[b], m[b + 1], m[b + 2], m[b + 3]);
    let w = h.old(x);
    assert(w == m[b] + 256 * m[b + 1] + 65536 * m[b + 2] + 16777216 * m[b + 3]);
    let e = store::event(h, a, p, w);
    assert(e.bytes =~= spec_u32_le_bytes(w));
    assert forall|j: int| 0 <= j < e.width implies m.dom().contains(b + j) && #[trigger] e.bytes[j]
        == m[b + j] by {
        assert(j == 0 || j == 1 || j == 2 || j == 3);
    }
}

} // verus!
