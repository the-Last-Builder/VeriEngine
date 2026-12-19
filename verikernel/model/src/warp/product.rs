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

mod controls;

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

/// Attach the same exact computation to *any* physical successor.
pub proof fn lemma_lift(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Map<(u32, int), Cut>>,
    next: Seq<ThreadState>,
) -> (post: WarpState)
    requires
        participants(contexts),
        mma_step(lines, contexts[0], pre.threads, MmaStep::Next(next)),
        ideal_inputs(lines[pre.threads[0].pc as int]->Inst_inst, pre, packed),
    ensures
        round(lines, contexts, pre, packed, post, packed),
        post.threads == next,
{
    lemma_mma_success(lines, contexts[0], pre.threads, next);
    let inst = lines[pre.threads[0].pc as int]->Inst_inst;
    WarpState { threads: next, ideals: ideal_commit(inst, pre, packed), traces: pre.traces }
}

pub proof fn lemma_progress(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Map<(u32, int), Cut>>,
) -> (post: WarpState)
    requires
        ready(lines, contexts, pre, packed),
    ensures
        round(lines, contexts, pre, packed, post, packed),
        !mma_step(lines, contexts[0], pre.threads, MmaStep::Unsupported),
{
    hide(Bf16Dot::permits);
    hide(Bf16Dot::has_headroom);
    let inst = lines[pre.threads[0].pc as int]->Inst_inst;
    let r = r_bank(pre.threads);
    let f = f_bank(pre.threads);
    let arch = contexts[0].target_arch;
    assert(mma_operands(inst, r, f));
    assert forall|row: int, col: int| 0 <= row < 16 && 0 <= col < 8 implies mma_cell_feasible(
        arch,
        #[trigger] mma_dot(inst, r, f, row, col),
    ) by {
        lemma_dot_exists(mma_dot(inst, r, f, row, col), arch);
    }
    lemma_mma_cells_compose(arch, inst, r, f);
    let w = choose|w| mma_writes(arch, inst, r, f, w);
    lemma_mma_commit(lines, contexts[0], pre.threads, w);
    lemma_lift(lines, contexts, pre, packed, commit(pre.threads, w))
}

/// Recover a single joint write for the observed post-state. The common
/// fetch and target are those of each actual participating context.
pub proof fn lemma_snapshot(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Map<(u32, int), Cut>>,
    post: WarpState,
    after: Seq<Map<(u32, int), Cut>>,
) -> (w: Seq<Seq<(RegF32, u32)>>)
    requires
        round(lines, contexts, pre, packed, post, after),
    ensures
        post.threads == commit(pre.threads, w),
        ({
            let inst = lines[pre.threads[0].pc as int]->Inst_inst;
            let r = r_bank(pre.threads);
            let f = f_bank(pre.threads);
            &&& mma_operands(inst, r, f)
            &&& mma_writes(contexts[0].target_arch, inst, r, f, w)
            &&& forall|l: int|
                0 <= l < 32 ==> {
                    &&& #[trigger] pre.threads[l].pc == pre.threads[0].pc
                    &&& lines[pre.threads[l].pc as int] == (FlatPtxLine::Inst { inst })
                    &&& contexts[l].target_arch == contexts[0].target_arch
                }
        }),
{
    lemma_mma_success(lines, contexts[0], pre.threads, post.threads)
}

/// Both interpretations select the same physical register and half at k.
/// Distinct contraction indices select distinct slots even when ids repeat.
pub proof fn lemma_term(
    inst: KernelInst,
    pre: WarpState,
    packed: Seq<Map<(u32, int), Cut>>,
    row: int,
    col: int,
    k: int,
    j: int,
)
    requires
        ideal_inputs(inst, pre, packed),
        mma_operands(inst, r_bank(pre.threads), f_bank(pre.threads)),
        0 <= row < 16,
        0 <= col < 8,
        0 <= k < 16,
        0 <= j < 16,
    ensures
        ({
            let r = r_bank(pre.threads);
            let dot = mma_dot(inst, r, f_bank(pre.threads), row, col);
            let (la, ia, ha) = a_slot(row, k);
            let (lb, ib, hb) = b_slot(k, col);
            let a = inst->MmaSyncBf16M16N8K16_a_r4[ia].id;
            let b = inst->MmaSyncBf16M16N8K16_b_r2[ib].id;
            &&& readable(r, la, a) && readable(r, lb, b)
            &&& dot.a[k] == bf16_half(r[la][a as int]->Some_0, ha)
            &&& dot.b[k] == bf16_half(r[lb][b as int]->Some_0, hb)
            &&& packed[la].contains_key((a, ha)) && packed[lb].contains_key((b, hb))
            &&& ideal_product(inst, packed, row, col, k) == packed[la][(a, ha)].mul(
                packed[lb][(b, hb)],
            )
            &&& j != k ==> a_slot(row, j) != a_slot(row, k) && b_slot(j, col) != b_slot(k, col)
        }),
{
    lemma_mma_term(inst, r_bank(pre.threads), f_bank(pre.threads), row, col, k, j);
    lemma_fragment_coverage(row, col, k);
    let (la, ia, ha) = a_slot(row, k);
    let (lb, ib, hb) = b_slot(k, col);
    assert(packed_pair(packed[la], inst->MmaSyncBf16M16N8K16_a_r4[ia].id));
    assert(packed_pair(packed[lb], inst->MmaSyncBf16M16N8K16_b_r2[ib].id));
}

/// The error radius is relative to the decoded *physical* dot. Comparing
/// with `ideal_dot` also requires accounting for earlier input errors.
pub proof fn lemma_cell(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Map<(u32, int), Cut>>,
    post: WarpState,
    after: Seq<Map<(u32, int), Cut>>,
    row: int,
    col: int,
) -> (bits: u32)
    requires
        round(lines, contexts, pre, packed, post, after),
        0 <= row < 16,
        0 <= col < 8,
    ensures
        ({
            let (l, i) = cd_slot(row, col);
            let arch = contexts[l].target_arch;
            let inst = lines[pre.threads[0].pc as int]->Inst_inst;
            let c = inst->MmaSyncBf16M16N8K16_c_f4[i];
            let d = inst->MmaSyncBf16M16N8K16_d_f4[i];
            let dot = mma_dot(inst, r_bank(pre.threads), f_bank(pre.threads), row, col);
            let value = ideal_dot(inst, pre, packed, row, col);
            &&& spec_current_f(pre.threads[l], c) == Ok(dot.c as int)
            &&& ideal_reg(pre.threads[l], pre.ideals[l], c) is Some
            &&& post.ideals[l].regs.get(d.id) == Some(value)
            &&& ideal_reg(post.threads[l], post.ideals[l], d) == Some(value)
            &&& spec_current_f(post.threads[l], d) == Ok(bits as int)
            &&& dot.permits(arch, bits) && Storage::F32.finite(bits as int)
            &&& dot.has_headroom(arch) && dot.decoded(16).valid
            &&& abs(Storage::F32.decode(bits as int) - dot.decoded(16).x) <= rat_real(
                dot.radius(arch),
            )
        }),
{
    hide(Bf16Dot::permits);
    hide(Bf16Dot::has_headroom);
    hide(ideal_dot);
    let w = lemma_snapshot(lines, contexts, pre, packed, post, after);
    let inst = lines[pre.threads[0].pc as int]->Inst_inst;
    let arch = contexts[0].target_arch;
    let (l, i) = cd_slot(row, col);
    lemma_fragment_coverage(row, col, 0);
    lemma_mma_cell(lines, contexts[0], pre.threads, post.threads, row, col);
    lemma_mma_output(arch, inst, r_bank(pre.threads), f_bank(pre.threads), w, row, col);
    lemma_mma_commit(lines, contexts[0], pre.threads, w);
    let d = inst->MmaSyncBf16M16N8K16_d_f4;
    let bits = w[l][i].1;
    assert(spec_current_f(post.threads[l], d[i]) == Ok(bits as int));
    assert(d@.no_duplicates());
    assert(post.ideals[l].regs.get(d[i].id) == Some(ideal_dot(inst, pre, packed, row, col)));
    lemma_dot_error(mma_dot(inst, r_bank(pre.threads), f_bank(pre.threads), row, col), arch, bits);
    bits
}

pub proof fn lemma_frame(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Map<(u32, int), Cut>>,
    post: WarpState,
    after: Seq<Map<(u32, int), Cut>>,
    l: int,
)
    requires
        round(lines, contexts, pre, packed, post, after),
        0 <= l < 32,
    ensures
        after == packed,
        post.traces == pre.traces,
        post.ideals[l].words == pre.ideals[l].words,
        ({
            let s = pre.threads[l];
            let t = post.threads[l];
            let d = lines[s.pc as int]->Inst_inst->MmaSyncBf16M16N8K16_d_f4;
            &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
            &&& t.pc == s.pc + 1 && t.scalar_ordinal == s.scalar_ordinal
            &&& t.r == s.r && t.rd == s.rd && t.h == s.h && t.p == s.p && t.mem == s.mem
            &&& forall|id: int|
                0 <= id < s.f.len() && (forall|i: int| 0 <= i < 4 ==> id != #[trigger] d[i].id)
                    ==> #[trigger] t.f[id] == s.f[id]
            &&& forall|id: u32|
                (forall|i: int| 0 <= i < 4 ==> id != #[trigger] d[i].id)
                    ==> #[trigger] post.ideals[l].regs.get(id) == pre.ideals[l].regs.get(id)
        }),
{
    hide(ideal_dot);
    lemma_mma_frame(lines, contexts[0], pre.threads, post.threads, l);
    assert(pre.threads[l].pc == pre.threads[0].pc);
}

} // verus!
