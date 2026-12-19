//! Verified proof lemmas for `warp` declarative specifications.
pub mod core {
    use crate::model_proofs::fragments::core::*;
    use verikernel_model::fragments::*;
    use verikernel_model::ir::*;
    use verikernel_model::operational::*;
    use verikernel_model::warp::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_word(bank: Seq<Option<int>>, id: int, bits: u32)
    requires
        0 <= id < bank.len(),
    ensures
        words(bank)[id] == Some(bits) <==> bank[id] == Some(bits as int),
{
}

/// Every allowed write, not merely some selection from the enclosure, can step.
pub proof fn lemma_mma_commit(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    pre: Seq<ThreadState>,
    w: Seq<Seq<(RegF32, u32)>>,
)
    requires
        at_mma(lines, pre),
        mma_sync(
            ctx.target_arch,
            lines[pre[0].pc as int]->Inst_inst,
            r_bank(pre),
            f_bank(pre),
            MmaResult::Writes(w),
        ),
    ensures
        mma_step(lines, ctx, pre, MmaStep::Next(commit(pre, w))),
        !mma_step(lines, ctx, pre, MmaStep::Unsupported),
        forall|lane: int, i: int|
            0 <= lane < 32 && 0 <= i < 4 ==> {
                let (dst, bits) = #[trigger] w[lane][i];
                spec_current_f(commit(pre, w)[lane], dst) == Ok(bits as int)
            },
{
    let inst = lines[pre[0].pc as int]->Inst_inst;
    let d = inst->MmaSyncBf16M16N8K16_d_f4;
    assert(mma_writes(ctx.target_arch, inst, r_bank(pre), f_bank(pre), w));
    assert forall|lane: int, i: int| 0 <= lane < 32 && 0 <= i < 4 implies {
        let (dst, bits) = #[trigger] w[lane][i];
        spec_current_f(commit(pre, w)[lane], dst) == Ok(bits as int)
    } by {
        // The C read matches a trigger of mma_operands for this lane and
        // position. Use the resulting D bound and the four destination
        // equalities to identify the matching arm of commit.
        assert(readable(f_bank(pre), lane, inst->MmaSyncBf16M16N8K16_c_f4[i].id));
        assert(d[i].id < f_bank(pre)[lane].len());
        assert(d@.no_duplicates());
        assert(w[lane][0].0 == d[0] && w[lane][1].0 == d[1] && w[lane][2].0 == d[2] && w[lane][3].0
            == d[3]);
    }
}

/// Recover the joint result for the very instruction fetched by all lanes.
/// The witness must also reproduce this specific `post`; choosing any permitted
/// write without that equality would lose the link to the observed registers.
pub proof fn lemma_mma_success(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    pre: Seq<ThreadState>,
    post: Seq<ThreadState>,
) -> (w: Seq<Seq<(RegF32, u32)>>)
    requires
        mma_step(lines, ctx, pre, MmaStep::Next(post)),
    ensures
        at_mma(lines, pre),
        mma_sync(
            ctx.target_arch,
            lines[pre[0].pc as int]->Inst_inst,
            r_bank(pre),
            f_bank(pre),
            MmaResult::Writes(w),
        ),
        post == commit(pre, w),
        post.len() == 32,
{
    let inst = lines[pre[0].pc as int]->Inst_inst;
    choose|w|
        mma_sync(ctx.target_arch, inst, r_bank(pre), f_bank(pre), MmaResult::Writes(w)) && post
            == commit(pre, w)
}

// The frame lists what survives a step. The lane advances by one flat PC
// without consuming a scalar arithmetic choice. All non-D F slots keep their
// exact old option, including None. No memory synchronization is modeled.
pub proof fn lemma_mma_frame(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    pre: Seq<ThreadState>,
    post: Seq<ThreadState>,
    lane: int,
)
    requires
        mma_step(lines, ctx, pre, MmaStep::Next(post)),
        0 <= lane < 32,
    ensures
        post.len() == 32,
        ({
            let s = pre[lane];
            let t = post[lane];
            let d = lines[s.pc as int]->Inst_inst->MmaSyncBf16M16N8K16_d_f4;
            &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
            &&& t.pc == s.pc + 1 && t.scalar_ordinal == s.scalar_ordinal
            &&& t.r == s.r && t.rd == s.rd && t.h == s.h && t.p == s.p && t.mem == s.mem
            &&& forall|id: int|
                0 <= id < s.f.len() && (forall|i: int| 0 <= i < 4 ==> id != #[trigger] d[i].id)
                    ==> #[trigger] t.f[id] == s.f[id]
        }),
{
    let w = lemma_mma_success(lines, ctx, pre, post);
    let inst = lines[pre[0].pc as int]->Inst_inst;
    let d = inst->MmaSyncBf16M16N8K16_d_f4;
    assert(pre[lane].pc == pre[0].pc);
    assert(w[lane][0].0 == d[0] && w[lane][1].0 == d[1] && w[lane][2].0 == d[2] && w[lane][3].0
        == d[3]);
    assert(spec_opt_seq_bounded(post[lane].f, 4294967296));
}

/// C is read from the pre-state even if it aliases this or another D. Each committed
/// D is permitted for the dot gathered from the same full warp snapshot.
pub proof fn lemma_mma_cell(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    pre: Seq<ThreadState>,
    post: Seq<ThreadState>,
    row: int,
    col: int,
)
    requires
        mma_step(lines, ctx, pre, MmaStep::Next(post)),
        0 <= row < 16,
        0 <= col < 8,
    ensures
        ({
            let inst = lines[pre[0].pc as int]->Inst_inst;
            let (lane, i) = cd_slot(row, col);
            let dot = mma_dot(inst, r_bank(pre), f_bank(pre), row, col);
            let c = inst->MmaSyncBf16M16N8K16_c_f4[i];
            let d = inst->MmaSyncBf16M16N8K16_d_f4[i];
            &&& spec_current_f(pre[lane], c) == Ok(dot.c as int)
            &&& exists|bits: u32|
                dot.permits(ctx.target_arch, bits) && spec_current_f(post[lane], d) == Ok(
                    bits as int,
                )
        }),
{
    let w = lemma_mma_success(lines, ctx, pre, post);
    let inst = lines[pre[0].pc as int]->Inst_inst;
    let (lane, i) = cd_slot(row, col);
    let d = inst->MmaSyncBf16M16N8K16_d_f4;
    let c = inst->MmaSyncBf16M16N8K16_c_f4[i];
    // Use the same w twice: lemma_mma_output relates its bits to the dot,
    // and lemma_mma_commit relates them to the lane's post-state. These bits
    // witness the existential for this cell even if other words are allowed.
    lemma_fragment_coverage(row, col, 0);
    lemma_mma_output(ctx.target_arch, inst, r_bank(pre), f_bank(pre), w, row, col);
    assert(readable(f_bank(pre), lane, c.id));
    lemma_mma_commit(lines, ctx, pre, w);
    assert(spec_current_f(post[lane], d[i]) == Ok(w[lane][i].1 as int));
}

} // verus!
}

pub mod product {
    use crate::model_proofs::fragments::core::*;
    use crate::model_proofs::hardware_tensor::feasibility::*;
    use crate::model_proofs::warp::core::*;
    use verikernel_model::fragments::*;
    use verikernel_model::hardware::tensor::feasibility::*;
    use verikernel_model::hardware::tensor::Bf16Dot;
    use verikernel_model::ideal::*;
    use verikernel_model::ir::*;
    use verikernel_model::operational::*;
    use verikernel_model::warp::product::*;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::shuffle::*;
    use verikernel_model::warp::*;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::*;
    use vstd::prelude::*;

    verus! {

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
}

pub mod shuffle {
    use verikernel_model::fragments::*;
    use verikernel_model::ideal::*;
    use verikernel_model::ir::*;
    use verikernel_model::operational::*;
    use verikernel_model::warp::shuffle::*;
    use verikernel_model::warp::*;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;

    verus! {

/// The full-width butterfly is a permutation, including the identity at offset zero.
pub proof fn lemma_shuffle_peer(lane: int, offset: u32)
    requires
        0 <= lane < 32,
        offset < 32,
    ensures
        0 <= shuffle_peer(lane, offset) < 32,
        shuffle_peer(shuffle_peer(lane, offset), offset) == lane,
{
    let l = lane as u32;
    assert((l ^ offset) < 32u32) by (bit_vector)
        requires
            l < 32,
            offset < 32,
    ;
    assert(((l ^ offset) ^ offset) == l) by (bit_vector);
}

/// Construct the unique joint successor directly from per-lane operand facts.
pub proof fn lemma_shuffle_commit(
    lines: Seq<FlatPtxLine>,
    pre: Seq<ThreadState>,
    dst: RegF32,
    src: RegF32,
    offset: u32,
) -> (post: Seq<ThreadState>)
    requires
        warp_ready(lines, pre),
        lines[pre[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::ShflSyncBflyF32 {
                dst_f: dst,
                src_f: src,
                offset,
                clamp: 31,
                membermask: u32::MAX,
            },
        }),
        offset < 32,
        forall|l: int|
            0 <= l < 32 ==> {
                &&& dst.id < #[trigger] pre[l].f.len()
                &&& spec_current_f(pre[l], src) is Ok
            },
    ensures
        shuffle_ready(lines, pre),
        shuffle_step(lines, pre) == Some(post),
        post.len() == 32,
{
    shuffle_step(lines, pre)->Some_0
}

/// Project an arbitrary successful step, including the full physical frame.
pub proof fn lemma_shuffle_lane(
    lines: Seq<FlatPtxLine>,
    pre: Seq<ThreadState>,
    post: Seq<ThreadState>,
    lane: int,
)
    requires
        shuffle_step(lines, pre) == Some(post),
        0 <= lane < 32,
    ensures
        shuffle_ready(lines, pre),
        post.len() == 32,
        pre[lane].pc == pre[0].pc,
        ({
            let inst = lines[pre[lane].pc as int]->Inst_inst;
            let src = inst->ShflSyncBflyF32_src_f;
            let dst = inst->ShflSyncBflyF32_dst_f;
            let peer = shuffle_peer(lane, inst->ShflSyncBflyF32_offset);
            let read = spec_current_f(pre[peer], src);
            let s = pre[lane];
            let t = post[lane];
            &&& 0 <= peer < 32 && read is Ok && 0 <= read->Ok_0 <= u32::MAX
            &&& dst.id < s.f.len() && spec_current_f(t, dst) == read
            &&& t == spec_with_pc(spec_set_f(s, dst.id, read->Ok_0), s.pc + 1)
            &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
            &&& t.pc == s.pc + 1 && t.scalar_ordinal == s.scalar_ordinal
            &&& t.r == s.r && t.rd == s.rd && t.h == s.h && t.p == s.p && t.mem == s.mem
            &&& forall|id: int|
                0 <= id < s.f.len() && id != dst.id ==> #[trigger] t.f[id] == s.f[id]
        }),
{
    assert(pre[lane].pc == pre[0].pc);
    let inst = lines[pre[0].pc as int]->Inst_inst;
    let offset = inst->ShflSyncBflyF32_offset;
    lemma_shuffle_peer(lane, offset);
    let peer = shuffle_peer(lane, offset);
    assert(pre[peer].pc == pre[0].pc);
    assert(inst->ShflSyncBflyF32_dst_f.id < pre[peer].f.len());
    assert(spec_current_f(pre[peer], inst->ShflSyncBflyF32_src_f) is Ok);
    assert(spec_opt_seq_bounded(post[lane].f, 4294967296));
}

pub proof fn lemma_ideal_shuffle_commit(
    lines: Seq<FlatPtxLine>,
    pre: Seq<ThreadState>,
    v: Seq<IdealValues>,
) -> (w: Seq<IdealValues>)
    requires
        shuffle_step(lines, pre) is Some,
        v.len() == 32,
    ensures
        ideal_shuffle_step(lines, pre, v) == Some(w),
        w.len() == 32,
{
    ideal_shuffle_step(lines, pre, v)->Some_0
}

/// Both observed projections come from the same physical peer in the same snapshot.
pub proof fn lemma_ideal_shuffle_lane(
    lines: Seq<FlatPtxLine>,
    pre: Seq<ThreadState>,
    post: Seq<ThreadState>,
    v: Seq<IdealValues>,
    w: Seq<IdealValues>,
    lane: int,
)
    requires
        shuffle_step(lines, pre) == Some(post),
        ideal_shuffle_step(lines, pre, v) == Some(w),
        0 <= lane < 32,
    ensures
        v.len() == 32 && w.len() == 32,
        ({
            let inst = lines[pre[lane].pc as int]->Inst_inst;
            let src = inst->ShflSyncBflyF32_src_f;
            let dst = inst->ShflSyncBflyF32_dst_f;
            let peer = shuffle_peer(lane, inst->ShflSyncBflyF32_offset);
            &&& 0 <= peer < 32
            &&& w[lane] == write_ideal_reg(v[lane], dst, v[peer].regs.get(src.id))
            &&& w[lane].regs.get(dst.id) == v[peer].regs.get(src.id)
            &&& ideal_reg(post[lane], w[lane], dst) == ideal_reg(pre[peer], v[peer], src)
            &&& w[lane].words == v[lane].words
            &&& forall|id: u32|
                id != dst.id ==> #[trigger] w[lane].regs.get(id) == v[lane].regs.get(id)
        }),
{
    lemma_shuffle_lane(lines, pre, post, lane);
}

} // verus!
}
