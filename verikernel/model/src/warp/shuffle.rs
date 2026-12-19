//! One full-warp `shfl.sync.bfly.b32` on F32 registers. The caller must establish
//! that these are the 32 live participants in physical lane order at the same
//! dynamic instruction. Equal PCs alone prove neither participation nor convergence.
//! This transition supplies no scheduling, memory visibility or progress guarantee.
use super::*;
use crate::ideal::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;

verus! {

pub open spec fn shuffle_peer(lane: int, offset: u32) -> int
    recommends
        0 <= lane < 32,
        offset < 32,
{
    ((lane as u32) ^ offset) as int
}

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

pub open spec fn supported(inst: KernelInst) -> bool {
    match inst {
        KernelInst::ShflSyncBflyF32 { offset, clamp, membermask, .. } => {
            offset < 32 && clamp == 31 && membermask == u32::MAX
        },
        _ => false,
    }
}

/// Check the actual fetch and every bank before projecting any source word.
/// A destination need not be initialized unless it is also the source.
pub open spec fn shuffle_ready(lines: Seq<FlatPtxLine>, pre: Seq<ThreadState>) -> bool {
    &&& warp_ready(lines, pre)
    &&& match lines[pre[0].pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::ShflSyncBflyF32 { dst_f, src_f, .. } } => {
            &&& supported(lines[pre[0].pc as int]->Inst_inst)
            &&& forall|l: int|
                0 <= l < 32 ==> {
                    &&& dst_f.id < #[trigger] pre[l].f.len()
                    &&& spec_current_f(pre[l], src_f) is Ok
                }
        },
        _ => false,
    }
}

/// `None` means this step is unavailable, not a partial write or a scalar fallback.
/// All reads use `pre`, including both sides of an in-place exchange.
pub open spec fn shuffle_step(lines: Seq<FlatPtxLine>, pre: Seq<ThreadState>) -> Option<
    Seq<ThreadState>,
> {
    if !shuffle_ready(lines, pre) {
        None
    } else {
        let inst = lines[pre[0].pc as int]->Inst_inst;
        let src = inst->ShflSyncBflyF32_src_f;
        let dst = inst->ShflSyncBflyF32_dst_f;
        let offset = inst->ShflSyncBflyF32_offset;
        Some(
            Seq::new(
                32,
                |l: int|
                    {
                        let bits = spec_current_f(pre[shuffle_peer(l, offset)], src)->Ok_0;
                        spec_with_pc(spec_set_f(pre[l], dst.id, bits), pre[l].pc + 1)
                    },
            ),
        )
    }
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

/// As for `MovF32`, transport the override itself, not a decoded substitute.
/// An absent peer override clears the destination. Nonfinite words may move,
/// but `ideal_reg` cannot read a real from them, even with an override.
pub open spec fn ideal_shuffle_step(
    lines: Seq<FlatPtxLine>,
    pre: Seq<ThreadState>,
    v: Seq<IdealValues>,
) -> Option<Seq<IdealValues>> {
    if !(shuffle_step(lines, pre) is Some) || v.len() != 32 {
        None
    } else {
        let inst = lines[pre[0].pc as int]->Inst_inst;
        let src = inst->ShflSyncBflyF32_src_f;
        let dst = inst->ShflSyncBflyF32_dst_f;
        let offset = inst->ShflSyncBflyF32_offset;
        Some(
            Seq::new(
                32,
                |l: int|
                    {
                        let peer = shuffle_peer(l, offset);
                        write_ideal_reg(v[l], dst, v[peer].regs.get(src.id))
                    },
            ),
        )
    }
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

// Concrete controls use a nonzero fetch PC and a destination that may alias the source.
spec fn example(dst: u32, src: u32, offset: u32, clamp: u32, membermask: u32) -> Seq<FlatPtxLine> {
    let inst = KernelInst::ShflSyncBflyF32 {
        dst_f: RegF32 { id: dst },
        src_f: RegF32 { id: src },
        offset,
        clamp,
        membermask,
    };
    seq![FlatPtxLine::Label { id: 1 }, FlatPtxLine::Inst { inst }, FlatPtxLine::Ret]
}

spec fn lanes() -> Seq<ThreadState> {
    let init = spec_initial_state_for_counts(0, 0, 0, 0, 2, Map::empty());
    Seq::new(
        32,
        |l: int|
            ThreadState {
                pc: 1,
                f: seq![
                    Some(
                        if l == 31 {
                            0x40000000int
                        } else {
                            0x3f800000int
                        },
                    ),
                    None,
                ],
                ..init
            },
    )
}

proof fn in_place_exchange() {
    let lines = example(0, 0, 31, 31, u32::MAX);
    let pre = lanes();
    let f = RegF32 { id: 0 };
    let v = Seq::new(
        32,
        |l: int|
            write_ideal_reg(
                empty_ideal(),
                f,
                Some(
                    if l == 31 {
                        Cut::point(7real)
                    } else {
                        Cut::point(5real)
                    },
                ),
            ),
    );
    let post = lemma_shuffle_commit(lines, pre, f, f, 31);
    let w = lemma_ideal_shuffle_commit(lines, pre, v);
    lemma_ideal_shuffle_lane(lines, pre, post, v, w, 0);
    lemma_ideal_shuffle_lane(lines, pre, post, v, w, 31);
    assert(shuffle_peer(0, 31) == 31 && shuffle_peer(31, 31) == 0) by (compute_only);
    assert(post[0].f[0] == Some(0x40000000int) && post[31].f[0] == Some(0x3f800000int));
    assert(post[31].pc == 2 && post[31].f[1] == None);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3f800000) && Storage::F32.finite(0x40000000)) by (compute_only);
    assert(ideal_reg(post[0], w[0], f) == Some(Cut::point(7real)));
    assert(ideal_reg(post[31], w[31], f) == Some(Cut::point(5real)));
    assert(shuffle_step(lines, post) == None);
    assert(ideal_shuffle_step(lines, pre, v.take(31)) == None);
}

proof fn raw_transport() {
    let lines = example(1, 0, 1, 31, u32::MAX);
    let src = RegF32 { id: 0 };
    let dst = RegF32 { id: 1 };
    let pre = lanes().update(1, spec_set_f(lanes()[1], 0, 0x7fc00000));
    let history = write_ideal_reg(empty_ideal(), dst, Some(Cut::point(9real)));
    let v = Seq::new(
        32,
        |l: int|
            if l == 1 {
                write_ideal_reg(history, src, Some(Cut::point(3real)))
            } else {
                history
            },
    );
    let post = lemma_shuffle_commit(lines, pre, dst, src, 1);
    let w = lemma_ideal_shuffle_commit(lines, pre, v);
    lemma_ideal_shuffle_lane(lines, pre, post, v, w, 0);
    lemma_ideal_shuffle_lane(lines, pre, post, v, w, 1);
    assert(shuffle_peer(0, 1) == 1 && shuffle_peer(1, 1) == 0) by (compute_only);
    reveal(vstd::arithmetic::power::pow);
    assert(!Storage::F32.finite(0x7fc00000) && Storage::F32.finite(0x3f800000)) by (compute_only);
    assert(post[0].f[1] == Some(0x7fc00000int) && w[0].regs.get(1) == Some(Cut::point(3real)));
    assert(ideal_reg(post[0], w[0], dst) == None);
    assert(w[1].regs.get(1) == None);
    assert(ideal_reg(post[1], w[1], dst) == Some(Cut::point(Storage::F32.decode(0x3f800000))));
}

proof fn blocked_steps() {
    let pre = lanes();
    let lines = example(1, 0, 0, 31, u32::MAX);
    let s = pre[31];
    lemma_shuffle_commit(lines, pre, RegF32 { id: 1 }, RegF32 { id: 0 }, 0);
    assert(shuffle_step(lines, pre.take(31)) == None);
    let mismatch = pre.update(31, spec_with_pc(s, 2));
    assert(mismatch[31].pc != mismatch[0].pc);
    assert(shuffle_step(lines, mismatch) == None);
    assert(shuffle_step(lines.take(1), pre) == None);
    let invalid = pre.update(31, spec_set_f(s, 0, 0x13f800000));
    assert(invalid[31].pc == 1 && !spec_state_well_formed(invalid[31]));
    assert(shuffle_step(lines, invalid) == None);
    let missing = pre.update(31, ThreadState { f: s.f.update(0, None), ..s });
    assert(warp_ready(lines, missing) && missing[31].f.len() == 2);
    assert(shuffle_step(lines, missing) == None);
    assert(ideal_shuffle_step(lines, missing, Seq::new(32, |_: int| empty_ideal())) == None);
    assert(pre[0].f.len() == 2);
    assert(shuffle_step(example(2, 0, 0, 31, u32::MAX), pre) == None);
    assert(shuffle_step(example(1, 2, 0, 31, u32::MAX), pre) == None);
    assert(shuffle_step(example(1, 0, 32, 31, u32::MAX), pre) == None);
    assert(shuffle_step(example(1, 0, 0, 30, u32::MAX), pre) == None);
    assert(shuffle_step(example(1, 0, 0, 31, 0x7fffffff), pre) == None);
}

} // verus!
