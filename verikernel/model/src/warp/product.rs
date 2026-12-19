//! A fetched BF16 MMA on a single warp snapshot. The caller supplies the reached
//! states and establishes that the lanes are live at the same dynamic visit.
//! `participants` checks their physical order, not their convergence or the
//! history that produced the packed operands.
use super::rounds::*;
use super::*;
use crate::hardware::tensor::feasibility::*;
use crate::hardware::tensor::Bf16Dot;
use crate::ideal::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;

verus! {

/// Each packed register is addressed by its physical id, then low/high half.
/// Repeated handles read the same pair; unused registers need no shadow.
pub open spec fn packed_pair(m: Map<(u32, int), Cut>, id: u32) -> bool {
    m.contains_key((id, 0)) && m.contains_key((id, 1))
}

pub open spec fn ideal_inputs(
    inst: KernelInst,
    pre: WarpState,
    packed: Seq<Map<(u32, int), Cut>>,
) -> bool {
    &&& full(pre) && packed.len() == 32
    &&& match inst {
        KernelInst::MmaSyncBf16M16N8K16 { a_r4, b_r2, c_f4, .. } => {
            forall|l: int, i: int|
                #![trigger packed_pair(packed[l], a_r4[i].id)]
                #![trigger packed_pair(packed[l], b_r2[i].id)]
                #![trigger ideal_reg(pre.threads[l], pre.ideals[l], c_f4[i])]
                0 <= l < 32 && 0 <= i < 4 ==> {
                    &&& packed_pair(packed[l], a_r4[i].id)
                    &&& i < 2 ==> packed_pair(packed[l], b_r2[i].id)
                    &&& ideal_reg(pre.threads[l], pre.ideals[l], c_f4[i]) is Some
                }
        },
        _ => false,
    }
}

pub open spec fn ideal_product(
    inst: KernelInst,
    packed: Seq<Map<(u32, int), Cut>>,
    row: int,
    col: int,
    k: int,
) -> Cut {
    let (la, ia, ha) = a_slot(row, k);
    let (lb, ib, hb) = b_slot(k, col);
    let a = inst->MmaSyncBf16M16N8K16_a_r4[ia];
    let b = inst->MmaSyncBf16M16N8K16_b_r2[ib];
    packed[la][(a.id, ha)].mul(packed[lb][(b.id, hb)])
}

pub open spec fn ideal_dot(
    inst: KernelInst,
    pre: WarpState,
    packed: Seq<Map<(u32, int), Cut>>,
    row: int,
    col: int,
) -> Cut
    recommends
        ideal_inputs(inst, pre, packed),
        0 <= row < 16,
        0 <= col < 8,
{
    let (l, i) = cd_slot(row, col);
    let c = inst->MmaSyncBf16M16N8K16_c_f4[i];
    ideal_reg(pre.threads[l], pre.ideals[l], c)->Some_0.add(
        quantity::sum_cuts(16, |k: int| ideal_product(inst, packed, row, col, k)),
    )
}

/// All four expressions close over the original warp, including every C
/// override. Only the destination map is updated, never the source snapshot.
pub open spec fn ideal_commit(
    inst: KernelInst,
    pre: WarpState,
    packed: Seq<Map<(u32, int), Cut>>,
) -> Seq<IdealValues>
    recommends
        ideal_inputs(inst, pre, packed),
{
    let d = inst->MmaSyncBf16M16N8K16_d_f4;
    Seq::new(
        32,
        |l: int|
            {
                let v = pre.ideals[l];
                let result = |i: int|
                    {
                        let (row, col) = cd_coord(l, i);
                        ideal_dot(inst, pre, packed, row, col)
                    };
                let regs = v.regs.insert(d[0].id, result(0)).insert(d[1].id, result(1)).insert(
                    d[2].id,
                    result(2),
                ).insert(d[3].id, result(3));
                IdealValues { regs, ..v }
            },
    )
}

/// Input-side criterion for progress; the headroom test is on the actual
/// physical banks, not the shadow or an existentially chosen dot.
pub open spec fn ready(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Map<(u32, int), Cut>>,
) -> bool {
    &&& participants(contexts) && at_mma(lines, pre.threads)
    &&& {
        let inst = lines[pre.threads[0].pc as int]->Inst_inst;
        let r = r_bank(pre.threads);
        let f = f_bank(pre.threads);
        &&& ideal_inputs(inst, pre, packed)
        &&& mma_operands(inst, r, f)
        &&& forall|row: int, col: int|
            0 <= row < 16 && 0 <= col < 8 ==> (#[trigger] mma_dot(
                inst,
                r,
                f,
                row,
                col,
            )).has_headroom(contexts[0].target_arch)
    }
}

/// No additional numerical filter on `Next`. In particular, ideal agreement
/// with the decoded result is not a condition of the transition.
pub open spec fn round(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Map<(u32, int), Cut>>,
    post: WarpState,
    after: Seq<Map<(u32, int), Cut>>,
) -> bool {
    &&& participants(contexts) && at_mma(lines, pre.threads)
    &&& mma_step(lines, contexts[0], pre.threads, MmaStep::Next(post.threads))
    &&& full(post) && post.traces == pre.traces && after == packed
    &&& {
        let inst = lines[pre.threads[0].pc as int]->Inst_inst;
        &&& ideal_inputs(inst, pre, packed)
        &&& post.ideals == ideal_commit(inst, pre, packed)
    }
}

} // verus!
