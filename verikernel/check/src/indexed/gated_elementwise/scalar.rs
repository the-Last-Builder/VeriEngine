//! Resolve each allowed hardware result while keeping the unrounded
//! logarithm, exponential and reciprocal in the ideal registers.
use super::super::{code::*, float::*, rounding::*, trace::*};
use super::activation::*;
use super::*;
use crate::model_proofs::hardware_ex2::{base, existence};
use verikernel_model::hardware::scalar::*;
use verikernel_model::operational::scalar::*;
use verimath_check::model_proofs::analysis::cut::*;

verus! {

pub open spec fn argument(t: real) -> Cut {
    Cut::point(t).mul(Cut::point(2real).log().reciprocal())
}

pub proof fn scale(a: Run, t: real) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Log2Scale(3, 0)),
        3 < a.s().f.len(),
        operand(a, 0),
        exact_at(a, 0) == Cut::point(t),
        rounded(a.bits(0), t),
        -1real <= t <= 0real,
        real_at(a, 0) <= 0real,
    ensures
        updated(a, b, 3, argument(t)),
        exponential::argument(t, b.bits(3)),
{
    hide(mul_rn_f32);
    reveal(spec_scalar_result);
    let arch = a.ctx().target_arch;
    let inst = Op::Log2Scale(3, 0).line()->Inst_inst;
    let x = a.bits(0);
    error::scale(t, x);
    let k = 0x3fb8aa3bint;
    let w = super::rounding::product(arch, x, k);
    let b = arithmetic(a, inst, 3, mul_rn_f32(arch, x, k), argument(t));
    assert(b.bits(3) == w);
    error::argument(t, x, w);
    b
}

pub proof fn exponent(a: Run, t: real) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Exp2(3, 3)),
        operand(a, 3),
        exact_at(a, 3) == argument(t),
        exponential::argument(t, a.bits(3)),
    ensures
        updated(a, b, 3, Cut::point(t).exp()),
        exponential::bounded(t, b.bits(3)),
{
    hide(ex2_approx_ftz_f32);
    reveal(spec_scalar_result);
    let arch = a.ctx().target_arch;
    let inst = Op::Exp2(3, 3).line()->Inst_inst;
    let x = a.bits(3);
    lemma_point(t);
    base::lemma_change_base(Cut::point(t));
    existence::lemma_nonpositive(arch, x);
    let b = arithmetic(a, inst, 3, ex2_approx_ftz_f32(arch, x), Cut::point(t).exp());
    exponential::result(arch, t, x, b.bits(3));
    b
}

pub proof fn invert(a: Run, e: Cut) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Rcp(4, 4)),
        operand(a, 3),
        operand(a, 4),
        exact_at(a, 4) == mass(e),
        e.wf(),
        e.nonnegative(),
        reciprocal::operands(a.bits(3), a.bits(4)),
    ensures
        updated(a, b, 4, inverse(e)),
        reciprocal::product(a.bits(3), a.bits(4), b.bits(4)),
{
    hide(rcp_approx_ftz_f32);
    reveal(spec_scalar_result);
    let arch = a.ctx().target_arch;
    let inst = Op::Rcp(4, 4).line()->Inst_inst;
    let x = a.bits(4);
    denominator(e);
    reciprocal::exists(arch, a.bits(3), x);
    let b = arithmetic(a, inst, 4, rcp_approx_ftz_f32(arch, x), inverse(e));
    reciprocal::bound(arch, a.bits(3), x, b.bits(4));
    b
}

} // verus!
