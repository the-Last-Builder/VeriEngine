//! Each scalar instruction updates physical bits and an ideal register.
//! All arithmetic choices come from the thread's own rounding stream.
use super::distance::*;
use super::estimate::*;
use super::number::*;
use crate::tiled::tail_gemm::{floating::*, grid::*, index::*, op::*, store::*};
use verikernel_model::operational::scalar::*;

verus! {

pub open spec fn value(z: Trace, d: u32) -> Float {
    fp(word_at(z, d), ideal_reg(z.st, z.iv, f(d))->Some_0)
}

pub open spec fn live(z: Trace, d: u32) -> bool {
    defined(z, d) && Storage::F32.finite(word_at(z, d)) && ideal_reg(z.st, z.iv, f(d)) is Some
}

pub open spec fn written(z: Trace, u: Trace, d: u32, x: Cut) -> bool {
    &&& u == computed(z, d, word_at(u, d), x)
    &&& live(u, d)
    &&& value(u, d).ideal == x
    &&& u.iv.regs.get(d) == Some(x)
}

pub proof fn preserved(z: Trace, u: Trace, d: u32)
    requires
        d < z.st.f.len(),
        written(z, u, d, value(u, d).ideal),
    ensures
        forall|i: u32| i != d && live(z, i) ==> #[trigger] live(u, i) && value(u, i) == value(z, i),
{
    assert forall|i: u32| i != d && live(z, i) implies #[trigger] live(u, i) && value(u, i)
        == value(z, i) by {
        assert(z.st.f[i as int] == u.st.f[i as int]);
        assert(z.iv.regs.get(i) == u.iv.regs.get(i));
    }
}

pub proof fn maximum(ec: Context, z: Trace, d: u32, a: u32, b: u32) -> (u: Trace)
    requires
        runs(ec, z, Op::Max(d, a, b)),
        d < z.st.f.len(),
        live(z, a),
        live(z, b),
        value(z, a).peak(),
        value(z, b).peak(),
    ensures
        ec.trace_at(u),
        written(z, u, d, greater(value(z, a).ideal, value(z, b).ideal)),
        value(u, d).peak(),
        val(word_at(u, d)) == max(val(word_at(z, a)), val(word_at(z, b))),
        value(z, a) == raw(word_at(z, a)) && value(z, b) == raw(word_at(z, b)) ==> value(u, d)
            == raw(word_at(u, d)),
{
    let x = value(z, a);
    let y = value(z, b);
    let m = top(ec.ctx.target_arch, x, y);
    let inst = KernelInst::MaxF32 { dst_f: f(d), lhs_f: f(a), rhs_f: f(b) };
    let res = max_f32(ec.ctx.target_arch, x.bits, y.bits);
    assert(spec_scalar_result(inst, ec.ctx.target_arch, z.st) == Ok(res)) by {
        reveal(spec_scalar_result);
    }
    let u = arithmetic(ec, z, inst, d, res, m.ideal);
    assert(word_at(u, d) == m.bits);
    u
}

pub proof fn multiply(ec: Context, z: Trace, d: u32, a: u32, b: u32) -> (u: Trace)
    requires
        runs(ec, z, Op::Product(d, a, b)),
        d < z.st.f.len(),
        live(z, a),
        live(z, b),
        exists|w: int| mul_rn_f32(ec.ctx.target_arch, word_at(z, a), word_at(z, b)).allows(w),
    ensures
        ec.trace_at(u),
        written(z, u, d, value(z, a).ideal.mul(value(z, b).ideal)),
        mul_rn_f32(ec.ctx.target_arch, word_at(z, a), word_at(z, b)).allows(word_at(u, d)),
{
    let inst = KernelInst::MulRnF32 {
        dst_f: f(d),
        lhs_f: f(a),
        rhs_f32: F32Operand::Reg { reg: f(b) },
    };
    let res = mul_rn_f32(ec.ctx.target_arch, word_at(z, a), word_at(z, b));
    assert(spec_scalar_result(inst, ec.ctx.target_arch, z.st) == Ok(res)) by {
        reveal(spec_scalar_result);
    }
    arithmetic(ec, z, inst, d, res, value(z, a).ideal.mul(value(z, b).ideal))
}

pub proof fn add(ec: Context, z: Trace, a: u32, b: u32) -> (u: Trace)
    requires
        runs(ec, z, Op::Plus(a, a, b)),
        live(z, a),
        live(z, b),
        exists|w: int| add_rn_f32(ec.ctx.target_arch, word_at(z, a), word_at(z, b)).allows(w),
    ensures
        ec.trace_at(u),
        written(z, u, a, value(z, a).ideal.add(value(z, b).ideal)),
        add_rn_f32(ec.ctx.target_arch, word_at(z, a), word_at(z, b)).allows(word_at(u, a)),
{
    let inst = KernelInst::AddRnF32 {
        dst_f: f(a),
        lhs_f: f(a),
        rhs_f32: F32Operand::Reg { reg: f(b) },
    };
    let res = add_rn_f32(ec.ctx.target_arch, word_at(z, a), word_at(z, b));
    assert(spec_scalar_result(inst, ec.ctx.target_arch, z.st) == Ok(res)) by {
        reveal(spec_scalar_result);
    }
    arithmetic(ec, z, inst, a, res, value(z, a).ideal.add(value(z, b).ideal))
}

pub proof fn accumulate(ec: Context, z: Trace, d: u32, a: u32, b: u32) -> (u: Trace)
    requires
        runs(ec, z, Op::Fma(d, a, b, d)),
        live(z, d),
        live(z, a),
        live(z, b),
        value(z, a).ideal.wf(),
        value(z, b).ideal.wf(),
        value(z, d).ideal.wf(),
        exists|w: int|
            fma_rn_f32(ec.ctx.target_arch, word_at(z, a), word_at(z, b), word_at(z, d)).allows(w),
    ensures
        ec.trace_at(u),
        written(z, u, d, value(z, d).ideal.add(value(z, a).ideal.mul(value(z, b).ideal))),
        fma_rn_f32(ec.ctx.target_arch, word_at(z, a), word_at(z, b), word_at(z, d)).allows(
            word_at(u, d),
        ),
{
    let inst = KernelInst::FmaRnF32 { dst_f: f(d), a_f: f(a), b_f: f(b), c_f: f(d) };
    let res = fma_rn_f32(ec.ctx.target_arch, word_at(z, a), word_at(z, b), word_at(z, d));
    assert(spec_scalar_result(inst, ec.ctx.target_arch, z.st) == Ok(res)) by {
        reveal(spec_scalar_result);
    }
    let x = value(z, a).ideal.mul(value(z, b).ideal);
    lemma_mul(value(z, a).ideal, value(z, b).ideal);
    lemma_add(x, value(z, d).ideal);
    arithmetic(ec, z, inst, d, res, x.add(value(z, d).ideal))
}

} // verus!
