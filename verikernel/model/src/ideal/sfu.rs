//! Exact transformations on the same successful scalar fetch as the physical
//! result. No requirement on the direction or size of its rounding error.
use super::*;
use verimath_model::analysis::{self, limits, positive, ring};

verus! {

/// The scale is part of the fetched multiply, not inferred from a familiar
/// word. Read the product before overwriting its register, including in place.
pub proof fn lemma_scaled_exponent(
    pre: ThreadState,
    next: ThreadState,
    v: IdealValues,
    delta: RegF32,
    arg: RegF32,
    dst: RegF32,
    bits: u32,
    score: Cut,
    shift: Cut,
)
    requires
        score.wf(),
        shift.wf(),
        ideal_reg(pre, v, delta) == Some(score.sub(shift)),
        Storage::F32.finite(bits as int),
        spec_current_f(next, arg) matches Ok(word) && Storage::F32.finite(word),
    ensures
        ({
            let scale = Constant::InvLog { n: 2 };
            let source = F32Operand::Rounded { value: scale, bits };
            let mul = KernelInst::MulRnF32 { dst_f: arg, lhs_f: delta, rhs_f32: source };
            let exp = KernelInst::Ex2ApproxF32 { dst_f: dst, src_f: arg, ftz: true };
            let x = score.sub(shift);
            let product = x.mul(scale.exact());
            let w = write_ideal_reg(v, arg, Some(product));
            &&& product.wf() && x.exp().wf() && x.exp().above(0real)
            &&& ideal_transfer(mul, pre, v) == Some(w)
            &&& ideal_transfer(exp, next, w) == Some(write_ideal_reg(w, dst, Some(x.exp())))
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    ex2::base::lemma_scaled_difference(score, shift);
}

/// On a positive exact operand the signed quotient agrees with the
/// reciprocal used by normalization. The stored word need not be exact.
pub proof fn lemma_reciprocal(pre: ThreadState, v: IdealValues, src: RegF32, dst: RegF32, x: Cut)
    requires
        x.wf(),
        x.above(0real),
        ideal_reg(pre, v, src) == Some(x),
    ensures
        x.reciprocal().wf(),
        x.reciprocal().above(0real),
        ideal_transfer(KernelInst::RcpApproxFtzF32 { dst_f: dst, src_f: src }, pre, v) == Some(
            write_ideal_reg(v, dst, Some(x.reciprocal())),
        ),
{
    hide(Storage::finite);
    hide(Storage::decode);
    analysis::lemma_point(0real);
    assert(x != Cut::point(0real));
    positive::lemma_reciprocal(x);
    limits::lemma_endpoints(x, 0real);
    ring::lemma_mul_one(x.reciprocal());
    reveal(Cut::div);
    reveal(Cut::abs);
}

} // verus!
