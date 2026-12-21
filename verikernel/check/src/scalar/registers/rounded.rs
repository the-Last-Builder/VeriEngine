//! Numerical inputs to one nearest-even operation. This view does not
//! replace an instruction or combine consecutive rounding sites.
use super::*;
use verimath_model::analysis::Cut;
use F32Operand::{Bits, Reg};

verus! {

pub(super) open spec fn arguments(inst: KernelInst) -> Option<
    (F32Operand, F32Operand, F32Operand),
> {
    match inst {
        KernelInst::FmaRnF32 { a_f, b_f, c_f, .. } => Some(
            (Reg { reg: a_f }, Reg { reg: b_f }, Reg { reg: c_f }),
        ),
        KernelInst::AddRnF32 { lhs_f, rhs_f32, .. } => Some(
            (Reg { reg: lhs_f }, Bits { bits: 0x3f800000 }, rhs_f32),
        ),
        KernelInst::SubRnF32 { lhs_f, rhs_f, .. } => Some(
            (Reg { reg: rhs_f }, Bits { bits: 0xbf800000 }, Reg { reg: lhs_f }),
        ),
        // The addend must be -0: adding +0 would turn a negative zero product positive.
        KernelInst::MulRnF32 { lhs_f, rhs_f32, .. } => Some(
            (Reg { reg: lhs_f }, rhs_f32, Bits { bits: 0x80000000 }),
        ),
        _ => None,
    }
}

pub(super) open spec fn evaluated(
    before: Seq<Option<Float>>,
    inst: KernelInst,
    a: Float,
    b: Float,
    c: Float,
    r: Float,
) -> bool {
    let args = arguments(inst);
    &&& args is Some
    &&& copied(before, args->Some_0.0, a)
    &&& copied(before, args->Some_0.1, b)
    &&& copied(before, args->Some_0.2, c)
    &&& fma_correct(a, b, c, r)
}

pub(super) closed spec fn transfer(
    before: Seq<Option<Float>>,
    after: Seq<Option<Float>>,
    inst: KernelInst,
) -> bool {
    let dst = spec_scalar_dst(inst);
    &&& dst is Some
    &&& writes(before, after, dst->Some_0)
    &&& exists|a: Float, b: Float, c: Float| #[trigger]
        evaluated(before, inst, a, b, c, after[dst->Some_0.id as int]->Some_0)
}

pub(super) proof fn lemma_transfer_intro(
    before: Seq<Option<Float>>,
    after: Seq<Option<Float>>,
    inst: KernelInst,
    a: Float,
    b: Float,
    c: Float,
    r: Float,
)
    requires
        spec_scalar_dst(inst) is Some,
        writes(before, after, spec_scalar_dst(inst)->Some_0),
        after[spec_scalar_dst(inst)->Some_0.id as int] == Some(r),
        evaluated(before, inst, a, b, c, r),
    ensures
        transfer(before, after, inst),
{
    assert(evaluated(
        before,
        inst,
        a,
        b,
        c,
        after[spec_scalar_dst(inst)->Some_0.id as int]->Some_0,
    ));
}

pub(super) fn step(bank: &mut Vec<Option<Float>>, inst: &KernelInst) -> (ok: bool)
    ensures
        ok ==> transfer(old(bank)@, final(bank)@, *inst),
{
    let (dst, x, y, z) = match inst {
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => (
            *dst_f,
            Reg { reg: *a_f },
            Reg { reg: *b_f },
            Reg { reg: *c_f },
        ),
        KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 } => (
            *dst_f,
            Reg { reg: *lhs_f },
            Bits { bits: 0x3f800000 },
            *rhs_f32,
        ),
        KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } => (
            *dst_f,
            Reg { reg: *rhs_f },
            Bits { bits: 0xbf800000 },
            Reg { reg: *lhs_f },
        ),
        KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => (
            *dst_f,
            Reg { reg: *lhs_f },
            *rhs_f32,
            Bits { bits: 0x80000000 },
        ),
        _ => return false,
    };
    let Some(a) = operand(bank, &x) else {
        return false;
    };
    let Some(b) = operand(bank, &y) else {
        return false;
    };
    let Some(c) = operand(bank, &z) else {
        return false;
    };
    let Some(r) = fma(a, b, c) else {
        return false;
    };
    assert(evaluated(bank@, *inst, a, b, c, r));
    put(bank, dst, r)
}

// Match the one real dispatch in both semantics. Register overrides, not
// decodes of previously rounded words, supply the ideal operands.
proof fn lemma_view(
    inst: KernelInst,
    ctx: ThreadContext,
    pre: ThreadState,
    v: IdealValues,
    i: int,
    j: int,
    k: int,
    x: real,
    y: real,
    z: real,
)
    requires
        arguments(inst) is Some,
        ({
            let (a, b, c) = arguments(inst)->Some_0;
            &&& spec_read_f32_operand(a, pre.f) == Ok(i)
            &&& spec_read_f32_operand(b, pre.f) == Ok(j)
            &&& spec_read_f32_operand(c, pre.f) == Ok(k)
            &&& ideal_f32(i, operand_override(v, a)) == Some(Cut::point(x))
            &&& ideal_f32(j, operand_override(v, b)) == Some(Cut::point(y))
            &&& ideal_f32(k, operand_override(v, c)) == Some(Cut::point(z))
        }),
    ensures
        spec_scalar_result(inst, ctx.target_arch, pre) == Ok(fma_rn_f32(ctx.target_arch, i, j, k)),
        ideal_transfer(inst, pre, v) == Some(
            write_ideal_reg(v, spec_scalar_dst(inst)->Some_0, Some(Cut::point(x * y + z))),
        ),
{
    reveal(spec_scalar_result);
    reveal(vstd::arithmetic::power::pow);
    let arch = ctx.target_arch;
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(x, y);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(x * y, z);
    match inst {
        KernelInst::AddRnF32 { rhs_f32, .. } => {
            assert(Storage::F32.decode(0x3f800000) == 1real) by (compute);
            verimath_check::model_proofs::analysis::limits::lemma_point_order(y, 1real);
            assert(y == 1real);
            verimath_check::model_proofs::analysis::addition::lemma_add_points(x, z);
            assert(x * y + z == x + z) by (nonlinear_arith)
                requires
                    y == 1real,
            ;
            crate::model_proofs::hardware_rounding::fused::lemma_results(arch, i, k);
            match rhs_f32 {
                Reg { .. } => {},
                Bits { .. } | F32Operand::Rounded { .. } => {},
            }
        },
        KernelInst::SubRnF32 { .. } => {
            assert(Storage::F32.decode(0xbf800000) == -1real) by (compute);
            verimath_check::model_proofs::analysis::limits::lemma_point_order(y, -1real);
            assert(y == -1real);
            assert(x * y + z == z - x) by (nonlinear_arith)
                requires
                    y == -1real,
            ;
            verimath_check::model_proofs::analysis::addition::lemma_add_points(x, 0real);
            verimath_check::model_proofs::analysis::addition::lemma_add_points(z, -x);
            crate::model_proofs::hardware_rounding::fused::lemma_results(arch, k, i);
        },
        KernelInst::MulRnF32 { rhs_f32, .. } => {
            assert(Storage::F32.decode(0x80000000) == 0real) by (compute);
            verimath_check::model_proofs::analysis::limits::lemma_point_order(z, 0real);
            assert(z == 0real);
            crate::model_proofs::hardware_rounding::fused::lemma_results(arch, i, j);
            match rhs_f32 {
                Reg { .. } => {},
                Bits { .. } | F32Operand::Rounded { .. } => {},
            }
        },
        _ => {},
    }
}

/// Resolve exactly the request at the current ordinal. Nonemptiness alone
/// is insufficient: the chosen word, not a representative, must be modeled.
pub(super) proof fn lemma_word(
    before: Seq<Option<Float>>,
    after: Seq<Option<Float>>,
    at: spec_fn(Cell) -> real,
    ctx: ThreadContext,
    pre: ThreadState,
    v: IdealValues,
    inst: KernelInst,
)
    requires
        represented(before, at, pre, v),
        transfer(before, after, inst),
    ensures
        spec_scalar_dst(inst) is Some,
        ({
            let dst = spec_scalar_dst(inst)->Some_0;
            let word = spec_scalar_word(inst, ctx, pre);
            let r = after[dst.id as int]->Some_0;
            let exact = Some(Cut::point(affine::eval(r.ideal, at)));
            &&& writes(before, after, dst)
            &&& word is Ok
            &&& models(r, at, word->Ok_0, exact)
            &&& ideal_transfer(inst, pre, v) == Some(write_ideal_reg(v, dst, exact))
        }),
{
    let r = after[spec_scalar_dst(inst)->Some_0.id as int]->Some_0;
    let (a, b, c) = choose|a: Float, b: Float, c: Float| #[trigger]
        evaluated(before, inst, a, b, c, r);
    let (u, w, t) = arguments(inst)->Some_0;
    lemma_operand(before, at, pre, v, u, a);
    lemma_operand(before, at, pre, v, w, b);
    lemma_operand(before, at, pre, v, t, c);
    let i = spec_read_f32_operand(u, pre.f)->Ok_0;
    let j = spec_read_f32_operand(w, pre.f)->Ok_0;
    let k = spec_read_f32_operand(t, pre.f)->Ok_0;
    lemma_view(
        inst,
        ctx,
        pre,
        v,
        i,
        j,
        k,
        affine::eval(a.ideal, at),
        affine::eval(b.ideal, at),
        affine::eval(c.ideal, at),
    );
    let result = fma_rn_f32(ctx.target_arch, i, j, k);
    assert(exists|word: int| result.allows(word));
    lemma_resolve_scalar(result, (ctx.scalar_choices)(pre.scalar_ordinal));
}

} // verus!
