//! In-register SFU sequences. Approximate exponentials and reciprocals
//! constrain the bit result without changing the ideal exponential or division.
use super::arithmetic::*;
use super::distance::*;
use super::number::*;
use crate::model_proofs::hardware_ex2::base::*;
use crate::model_proofs::ideal::sfu::*;
use crate::tiled::tail_gemm::{floating::*, grid::*, index::*, op::*, store::*};
use verikernel_model::operational::scalar::*;

verus! {

pub open spec fn weight_code(ls: Seq<FlatPtxLine>, pc: int, d: u32, a: u32, b: u32) -> bool {
    Op::Diff(d, a, b).at(ls, pc) && Op::Log2E(d, d).at(ls, pc + 1) && Op::Exp2(d, d).at(ls, pc + 2)
}

pub open spec fn triple(z: Trace, u: Trace, d: u32) -> bool {
    &&& u.ev == z.ev && u.st.mem == z.st.mem && u.iv.words == z.iv.words
    &&& u.st.r == z.st.r && u.st.rd == z.st.rd && u.st.p == z.st.p && u.st.h == z.st.h
    &&& u.st.pc == z.st.pc + 3 && u.st.f.len() == z.st.f.len()
    &&& forall|i: u32| i != d && live(z, i) ==> #[trigger] live(u, i) && value(u, i) == value(z, i)
    &&& forall|i: u32| i != d ==> #[trigger] u.iv.regs.get(i) == z.iv.regs.get(i)
}

pub proof fn unchanged(z: Trace, u: Trace, d: u32, i: u32)
    requires
        triple(z, u, d),
        i != d,
        live(z, i),
    ensures
        live(u, i),
        value(u, i) == value(z, i),
{
    assert(live(u, i));
}

pub open spec fn exponential(arch: TargetArch, x: Float, m: Float, w: int) -> bool {
    exists|d: int, t: int|
        sub_rn_f32(arch, x.bits, m.bits) == ScalarResult::Finite(set![d]) && mul_rn_f32(
            arch,
            d,
            0x3fb8aa3b,
        ) == ScalarResult::Finite(set![t]) && #[trigger] ex2_approx_ftz_f32(arch, t).allows(w)
            && #[trigger] Storage::F32.finite(d)
}

proof fn convert(ec: Context, z: Trace, d: u32, x: Cut, t: int) -> (u: Trace)
    requires
        runs(ec, z, Op::Log2E(d, d)),
        live(z, d),
        value(z, d).ideal == x,
        mul_rn_f32(ec.ctx.target_arch, word_at(z, d), 0x3fb8aa3b) == ScalarResult::Finite(set![t]),
        Storage::F32.finite(t),
    ensures
        ec.trace_at(u),
        written(z, u, d, x.mul(Constant::InvLog { n: 2 }.exact())),
        word_at(u, d) == t,
{
    let rhs = F32Operand::Rounded { value: Constant::InvLog { n: 2 }, bits: 0x3fb8aa3b };
    let inst = KernelInst::MulRnF32 { dst_f: f(d), lhs_f: f(d), rhs_f32: rhs };
    let res = mul_rn_f32(ec.ctx.target_arch, word_at(z, d), 0x3fb8aa3b);
    assert(Storage::F32.finite(0x3fb8aa3b)) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x3fb8aa3b)) by (compute);
    }
    assert(spec_scalar_result(inst, ec.ctx.target_arch, z.st) == Ok(res)) by {
        reveal(spec_scalar_result);
    }
    assert(res.allows(t));
    arithmetic(ec, z, inst, d, res, x.mul(Constant::InvLog { n: 2 }.exact()))
}

pub proof fn exponentiate(ec: Context, z: Trace, d: u32, a: u32, b: u32) -> (u: Trace)
    requires
        ec.trace_at(z),
        weight_code(ec.lines, z.st.pc as int, d, a, b),
        d < z.st.f.len(),
        live(z, a),
        live(z, b),
        value(z, a).peak(),
        value(z, b).peak(),
        val(word_at(z, a)) <= val(word_at(z, b)),
    ensures
        ec.trace_at(u),
        triple(z, u, d),
        live(u, d),
        value(u, d) == weight(value(z, a), value(z, b), word_at(u, d)),
        factor(value(z, a), value(z, b), word_at(u, d)),
        exponential(ec.ctx.target_arch, value(z, a), value(z, b), word_at(u, d)),
{
    hide(ideal_transfer);
    let x = value(z, a);
    let m = value(z, b);
    let arch = ec.ctx.target_arch;
    let (delta, t) = exponent(arch, x, m);
    let i = KernelInst::SubRnF32 { dst_f: f(d), lhs_f: f(a), rhs_f: f(b) };
    let res = sub_rn_f32(arch, x.bits, m.bits);
    let y = x.ideal.sub(m.ideal);
    assert(spec_scalar_result(i, arch, z.st) == Ok(res)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(i, z.st, z.iv) == Some(write_ideal_reg(z.iv, f(d), Some(y)))) by {
        reveal(ideal_transfer);
    }
    assert(res.allows(delta));
    let z1 = arithmetic(ec, z, i, d, res, y);
    assert(word_at(z1, d) == delta);
    let z2 = convert(ec, z1, d, y, t);
    let inst = KernelInst::Ex2ApproxF32 { dst_f: f(d), src_f: f(d), ftz: true };
    let r = ex2_approx_ftz_f32(arch, t);
    assert(spec_scalar_result(inst, arch, z2.st) == Ok(r)) by {
        reveal(spec_scalar_result);
    }
    lemma_scaled_difference(x.ideal, m.ideal);
    assert(ideal_transfer(inst, z2.st, z2.iv) == Some(write_ideal_reg(z2.iv, f(d), Some(y.exp()))))
        by {
        reveal(ideal_transfer);
    }
    let u = arithmetic(ec, z2, inst, d, r, y.exp());
    assert(exponential(arch, x, m, word_at(u, d)));
    assert forall|j: u32| j != d && live(z, j) implies #[trigger] live(u, j) && value(u, j)
        == value(z, j) by {
        assert(z.st.f[j as int] == u.st.f[j as int]);
        assert(z.iv.regs.get(j) == u.iv.regs.get(j));
    }
    u
}

pub proof fn reciprocal(ec: Context, z: Trace, d: u32) -> (u: Trace)
    requires
        runs(ec, z, Op::Rcp(d, d)),
        live(z, d),
        value(z, d).ideal.wf(),
        value(z, d).ideal.above(0real),
        exists|r: int| rcp_approx_ftz_f32(ec.ctx.target_arch, word_at(z, d)).allows(r),
    ensures
        ec.trace_at(u),
        written(z, u, d, value(z, d).ideal.reciprocal()),
        rcp_approx_ftz_f32(ec.ctx.target_arch, word_at(z, d)).allows(word_at(u, d)),
{
    let inst = KernelInst::RcpApproxFtzF32 { dst_f: f(d), src_f: f(d) };
    let res = rcp_approx_ftz_f32(ec.ctx.target_arch, word_at(z, d));
    assert(spec_scalar_result(inst, ec.ctx.target_arch, z.st) == Ok(res)) by {
        reveal(spec_scalar_result);
    }
    let x = value(z, d).ideal;
    lemma_reciprocal(z.st, z.iv, f(d), f(d), x);
    arithmetic(ec, z, inst, d, res, x.reciprocal())
}

pub proof fn normalize(ec: Context, z: Trace, n: u32, d: u32) -> (u: Trace)
    requires
        runs(ec, z, Op::Rcp(d, d)),
        Op::Product(n, n, d).at(ec.lines, z.st.pc as int + 1),
        live(z, n),
        live(z, d),
        n != d,
        value(z, d).ideal.wf(),
        value(z, d).ideal.above(0real),
        exists|r: int| rcp_approx_ftz_f32(ec.ctx.target_arch, word_at(z, d)).allows(r),
        forall|r: int| #[trigger]
            rcp_approx_ftz_f32(ec.ctx.target_arch, word_at(z, d)).allows(r) ==> exists|q: int|
             #[trigger]
                mul_rn_f32(ec.ctx.target_arch, word_at(z, n), r).allows(q),
    ensures
        ec.trace_at(u),
        live(u, n),
        value(u, n).ideal == value(z, n).ideal.div(value(z, d).ideal),
        u.iv.regs.get(n) == Some(value(u, n).ideal),
        u.st.p == z.st.p && u.st.h == z.st.h && u.st.f.len() == z.st.f.len(),
        u.st.r == z.st.r && u.st.rd == z.st.rd && u.st.pc == z.st.pc + 2 && u.ev == z.ev,
        rcp_approx_ftz_f32(ec.ctx.target_arch, word_at(z, d)).allows(word_at(u, d)),
        mul_rn_f32(ec.ctx.target_arch, word_at(z, n), word_at(u, d)).allows(word_at(u, n)),
{
    let r = reciprocal(ec, z, d);
    let u = multiply(ec, r, n, n, d);
    lemma_endpoints(value(z, d).ideal, 0real);
    reveal(Cut::abs);
    reveal(Cut::div);
    u
}

} // verus!
