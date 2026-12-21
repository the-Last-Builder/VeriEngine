//! Pair the hardware result cell with the exact point-valued transfer.
use super::floating::*;
use super::grid::*;
use super::index::*;
use super::op::*;
use super::round::*;
use super::store::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::operational::scalar::*;
use verimath_check::model_proofs::analysis::{addition, ring};

verus! {

pub open spec fn accumulator(z: Trace, i: int, x: real) -> bool {
    represents(z, 0, x) && accurate(i, x, word_at(z, 0))
}

pub open spec fn source(z: Trace, d: u32) -> bool {
    represents(z, d, actual(z, d)) && abs(actual(z, d)) <= 1real / 64real
}

pub proof fn accumulate(ec: Context, z: Trace, i: int, x: real) -> (u: Trace)
    requires
        runs(ec, z, Op::Fma(0, 1, 2, 0)),
        source(z, 1),
        source(z, 2),
        accumulator(z, i, x),
        i < 155648,
    ensures
        ec.trace_at(u),
        ({
            let y = x + actual(z, 1) * actual(z, 2);
            &&& accumulator(u, i + 1, y)
            &&& u == computed(z, 0, word_at(u, 0), Cut::point(y))
        }),
{
    let a = word_at(z, 1);
    let b = word_at(z, 2);
    let c = word_at(z, 0);
    let w = fma(ec.ctx.target_arch, i, x, a, b, c);
    let res = fma_rn_f32(ec.ctx.target_arch, a, b, c);
    let inst = KernelInst::FmaRnF32 { dst_f: f(0), a_f: f(1), b_f: f(2), c_f: f(0) };
    let y = Cut::point(x + val(a) * val(b));
    assert(spec_scalar_result(inst, ec.ctx.target_arch, z.st) == Ok(res)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(inst, z.st, z.iv) == Some(write_ideal_reg(z.iv, f(0), Some(y)))) by {
        ring::lemma_mul_points(val(a), val(b));
        addition::lemma_add_points(val(a) * val(b), x);
    }
    let u = arithmetic(ec, z, inst, 0, res, y);
    assert(word_at(u, 0) == w);
    u
}

pub proof fn join(ec: Context, z: Trace) -> (u: Trace)
    requires
        runs(ec, z, Op::Plus(0, 0, 1)),
        represents(z, 0, actual(z, 0)),
        abs(actual(z, 0)) <= 64real,
        represents(z, 1, actual(z, 1)),
        abs(actual(z, 1)) <= 64real,
    ensures
        ec.trace_at(u),
        ({
            let y = actual(z, 0) + actual(z, 1);
            &&& represents(u, 0, y)
            &&& u == computed(z, 0, word_at(u, 0), Cut::point(y))
            &&& abs(actual(u, 0) - y) <= 1real / 131072real
        }),
{
    let a = word_at(z, 0);
    let b = word_at(z, 1);
    let w = plus(ec.ctx.target_arch, a, b);
    let res = add_rn_f32(ec.ctx.target_arch, a, b);
    let inst = KernelInst::AddRnF32 {
        dst_f: f(0),
        lhs_f: f(0),
        rhs_f32: F32Operand::Reg { reg: f(1) },
    };
    let y = Cut::point(val(a) + val(b));
    assert(spec_scalar_result(inst, ec.ctx.target_arch, z.st) == Ok(res)) by {
        reveal(spec_scalar_result);
    }
    addition::lemma_add_points(val(a), val(b));
    let u = arithmetic(ec, z, inst, 0, res, y);
    assert(word_at(u, 0) == w);
    u
}

} // verus!
