//! Project a successful abstract cell onto the old physical banks, then onto
//! any actual joint write. Input headroom does not depend on a successful step.
use super::*;
use crate::model_proofs::fragments::core::*;
use crate::model_proofs::warp::core::*;
use crate::scalar::float::{packed::*, *};
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::warp::{
    rounds::{words::Packed, WarpState},
    *,
};
use verimath_check::numerics::affine::{self, Cell};
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;

verus! {

pub open spec fn gathered(
    arch: TargetArch,
    bank: &[Vec<Option<[Float; 2]>>],
    a_r4: Seq<Reg32>,
    b_r2: Seq<Reg32>,
    row: int,
    col: int,
    c: Float,
    out: Float,
) -> bool {
    exists|a: Seq<Float>, b: Seq<Float>|
        {
            &&& #[trigger] tensor::dot_correct(arch, a, b, c, out)
            &&& forall|k: int|
                0 <= k < 16 ==> packed_at(bank, a_r4, a_slot(row, k), #[trigger] a[k])
            &&& forall|k: int|
                0 <= k < 16 ==> packed_at(bank, b_r2, b_slot(k, col), #[trigger] b[k])
        }
}

/// The gather is over the instruction's operand arrays, not a dense register
/// ordering. C is read at the same position as D but from the old snapshot.
pub proof fn lemma_cell(
    arch: TargetArch,
    inst: KernelInst,
    pre: WarpState,
    packed: Seq<Packed>,
    bank: &[Vec<Option<[Float; 2]>>],
    at: spec_fn(Cell) -> real,
    row: int,
    col: int,
    c: Float,
    out: Float,
)
    requires
        0 <= row < 16,
        0 <= col < 8,
        values::represents(bank, pre, packed, at),
        product::ideal_inputs(inst, pre, packed),
        mma_operands(inst, r_bank(pre.threads), f_bank(pre.threads)),
        ({
            let (l, i) = cd_slot(row, col);
            values::operand(pre, l, inst->MmaSyncBf16M16N8K16_c_f4[i], c, at)
        }),
        gathered(
            arch,
            bank,
            inst->MmaSyncBf16M16N8K16_a_r4@,
            inst->MmaSyncBf16M16N8K16_b_r2@,
            row,
            col,
            c,
            out,
        ),
    ensures
        ({
            let dot = mma_dot(inst, r_bank(pre.threads), f_bank(pre.threads), row, col);
            let value = product::ideal_dot(inst, pre, packed, row, col);
            &&& Cut::point(affine::eval(out.ideal, at)) == value
            &&& dot.has_headroom(arch)
            &&& mma_cell_feasible(arch, dot)
            &&& forall|d: u32| #[trigger]
                dot.permits(arch, d) ==> models(out, at, d as int, Some(value))
        }),
{
    hide(Bf16Dot::has_headroom);
    hide(Bf16Dot::permits);
    hide(ideal_reg);
    hide(bf16_models);
    let a_r4 = inst->MmaSyncBf16M16N8K16_a_r4@;
    let b_r2 = inst->MmaSyncBf16M16N8K16_b_r2@;
    let (a, b) = choose|a: Seq<Float>, b: Seq<Float>|
        {
            &&& #[trigger] tensor::dot_correct(arch, a, b, c, out)
            &&& forall|k: int|
                0 <= k < 16 ==> packed_at(bank, a_r4, a_slot(row, k), #[trigger] a[k])
            &&& forall|k: int|
                0 <= k < 16 ==> packed_at(bank, b_r2, b_slot(k, col), #[trigger] b[k])
        };
    let f = f_bank(pre.threads);
    let dot = mma_dot(inst, r_bank(pre.threads), f, row, col);
    let (l, i) = cd_slot(row, col);
    lemma_fragment_coverage(row, col, 0);
    let reg = inst->MmaSyncBf16M16N8K16_c_f4[i];
    assert(readable(f, l, reg.id));
    lemma_word(pre.threads[l].f, reg.id as int, dot.c);
    assert(spec_current_f(pre.threads[l], reg) == Ok(dot.c as int));
    assert(ideal_reg(pre.threads[l], pre.ideals[l], reg) == Some(
        Cut::point(affine::eval(c.ideal, at)),
    ));
    assert(dot.a.len() == 16 && dot.b.len() == 16);
    assert forall|k: int|
        #![trigger dot.a[k]]
        #![trigger dot.b[k]]
        #![trigger product::ideal_product(inst, packed, row, col, k)]
        0 <= k < 16 implies {
        &&& bf16_models(a[k], at, dot.a[k], Cut::point(affine::eval(a[k].ideal, at)))
        &&& bf16_models(b[k], at, dot.b[k], Cut::point(affine::eval(b[k].ideal, at)))
        &&& product::ideal_product(inst, packed, row, col, k) == Cut::point(
            affine::eval(a[k].ideal, at) * affine::eval(b[k].ideal, at),
        )
    } by {
        crate::model_proofs::warp::product::lemma_term(inst, pre, packed, row, col, k, k);
        verimath_check::model_proofs::analysis::ring::lemma_mul_points(
            affine::eval(a[k].ideal, at),
            affine::eval(b[k].ideal, at),
        );
        values::lemma_source(bank, pre, packed, at, a_r4, a_slot(row, k), a[k]);
        values::lemma_source(bank, pre, packed, at, b_r2, b_slot(k, col), b[k]);
    }
    assert(tensor::operands(a, b, c, at, dot));
    verimath_check::model_proofs::opspec::quantity::lemma_sum_points(
        affine::eval(c.ideal, at),
        16,
        |k: int| exact(affine::eval(a[k].ideal, at)).times(exact(affine::eval(b[k].ideal, at))),
        |k: int| product::ideal_product(inst, packed, row, col, k),
    );
    assert(Cut::point(tensor::ideal(a, b, c, 16, at)) == product::ideal_dot(
        inst,
        pre,
        packed,
        row,
        col,
    ));
}

/// The fetched D can alias any C. Only the post-state is used to interpret D.
pub proof fn lemma_round(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Packed>,
    post: WarpState,
    after: Seq<Packed>,
    bank: &[Vec<Option<[Float; 2]>>],
    at: spec_fn(Cell) -> real,
    row: int,
    col: int,
    c: Float,
    out: Float,
)
    requires
        product::round(lines, contexts, pre, packed, post, after),
        0 <= row < 16,
        0 <= col < 8,
        values::represents(bank, pre, packed, at),
        ({
            let inst = lines[pre.threads[0].pc as int]->Inst_inst;
            let (l, i) = cd_slot(row, col);
            &&& values::operand(pre, l, inst->MmaSyncBf16M16N8K16_c_f4[i], c, at)
            &&& gathered(
                contexts[l].target_arch,
                bank,
                inst->MmaSyncBf16M16N8K16_a_r4@,
                inst->MmaSyncBf16M16N8K16_b_r2@,
                row,
                col,
                c,
                out,
            )
        }),
    ensures
        ({
            let inst = lines[pre.threads[0].pc as int]->Inst_inst;
            let (l, i) = cd_slot(row, col);
            values::operand(post, l, inst->MmaSyncBf16M16N8K16_d_f4[i], out, at)
        }),
{
    hide(Bf16Dot::permits);
    hide(models);
    hide(ideal_reg);
    hide(product::ideal_dot);
    hide(mma_dot);
    crate::model_proofs::warp::product::lemma_snapshot(lines, contexts, pre, packed, post, after);
    let inst = lines[pre.threads[0].pc as int]->Inst_inst;
    let (l, i) = cd_slot(row, col);
    lemma_cell(contexts[l].target_arch, inst, pre, packed, bank, at, row, col, c, out);
    crate::model_proofs::warp::product::lemma_cell(
        lines,
        contexts,
        pre,
        packed,
        post,
        after,
        row,
        col,
    );
}

} // verus!
