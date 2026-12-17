//! One converged, full-warp BF16 MMA transition, not a scheduler. The caller must supply
//! the actual flat program, one fixed context from its launch (only the common target is
//! used), and the 32 live, participating thread states in physical lane order. Equal PCs
//! alone do not establish participation or convergence at the same dynamic instruction.
//! Neither non-step outcome commits state. Only `NotMma` can defer to another instruction.
use crate::fragments::*;
use crate::ir::*;
use crate::operational::*;
use vstd::prelude::*;

mod controls;

verus! {

pub ghost enum MmaStep {
    NotMma,
    Unsupported,
    Next(Seq<ThreadState>),
}

pub open spec fn warp_ready(lines: Seq<FlatPtxLine>, pre: Seq<ThreadState>) -> bool {
    &&& pre.len() == 32
    &&& pre[0].pc < lines.len()
    &&& forall|l: int|
        0 <= l < 32 ==> {
            &&& #[trigger] pre[l].pc == pre[0].pc
            &&& spec_state_well_formed(pre[l])
        }
}

pub open spec fn at_mma(lines: Seq<FlatPtxLine>, pre: Seq<ThreadState>) -> bool {
    &&& warp_ready(lines, pre)
    &&& match lines[pre[0].pc as int] {
        FlatPtxLine::Inst { inst } => inst is MmaSyncBf16M16N8K16,
        _ => false,
    }
}

pub open spec fn words(bank: Seq<Option<int>>) -> Seq<Option<u32>> {
    Seq::new(
        bank.len(),
        |id: int|
            match bank[id] {
                Some(v) if 0 <= v <= u32::MAX => Some(v as u32),
                _ => None,
            },
    )
}

pub proof fn lemma_word(bank: Seq<Option<int>>, id: int, bits: u32)
    requires
        0 <= id < bank.len(),
    ensures
        words(bank)[id] == Some(bits) <==> bank[id] == Some(bits as int),
{
}

pub open spec fn r_bank(pre: Seq<ThreadState>) -> WarpBank {
    Seq::new(pre.len(), |l: int| words(pre[l].r))
}

pub open spec fn f_bank(pre: Seq<ThreadState>) -> WarpBank {
    Seq::new(pre.len(), |l: int| words(pre[l].f))
}

/// The fragment relation has already read *all* sources and requires four distinct D ids.
pub open spec fn commit(pre: Seq<ThreadState>, w: Seq<Seq<(RegF32, u32)>>) -> Seq<ThreadState>
    recommends
        w.len() == pre.len(),
        forall|l: int| 0 <= l < w.len() ==> #[trigger] w[l].len() == 4,
{
    Seq::new(
        pre.len(),
        |l: int|
            {
                let s = pre[l];
                let d = w[l];
                let f = Seq::new(
                    s.f.len(),
                    |id: int|
                        {
                            if id == d[0].0.id {
                                Some(d[0].1 as int)
                            } else if id == d[1].0.id {
                                Some(d[1].1 as int)
                            } else if id == d[2].0.id {
                                Some(d[2].1 as int)
                            } else if id == d[3].0.id {
                                Some(d[3].1 as int)
                            } else {
                                s.f[id]
                            }
                        },
                );
                ThreadState { pc: s.pc + 1, f, ..s }
            },
    )
}

/// No per-lane choice or fallback: a successor is the image of one allowed joint write.
pub open spec fn mma_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    pre: Seq<ThreadState>,
    out: MmaStep,
) -> bool {
    if !warp_ready(lines, pre) {
        out is Unsupported
    } else if !at_mma(lines, pre) {
        out is NotMma
    } else {
        let inst = lines[pre[0].pc as int]->Inst_inst;
        let r = r_bank(pre);
        let f = f_bank(pre);
        match out {
            MmaStep::NotMma => false,
            MmaStep::Unsupported => mma_sync(ctx.target_arch, inst, r, f, MmaResult::Unsupported),
            MmaStep::Next(post) => exists|w|
                mma_sync(ctx.target_arch, inst, r, f, MmaResult::Writes(w)) && post == commit(
                    pre,
                    w,
                ),
        }
    }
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
        assert(readable(f_bank(pre), lane, inst->MmaSyncBf16M16N8K16_c_f4[i].id));
        assert(d[i].id < f_bank(pre)[lane].len());
        assert(d@.no_duplicates());
        assert(w[lane][0].0 == d[0] && w[lane][1].0 == d[1] && w[lane][2].0 == d[2] && w[lane][3].0
            == d[3]);
    }
}

pub proof fn lemma_mma_step_total(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    pre: Seq<ThreadState>,
)
    ensures
        exists|out| mma_step(lines, ctx, pre, out),
        mma_step(lines, ctx, pre, MmaStep::Unsupported) <==> !mma_step(
            lines,
            ctx,
            pre,
            MmaStep::NotMma,
        ) && !exists|post| mma_step(lines, ctx, pre, MmaStep::Next(post)),
{
    if !warp_ready(lines, pre) {
        assert(mma_step(lines, ctx, pre, MmaStep::Unsupported));
    } else if !at_mma(lines, pre) {
        assert(mma_step(lines, ctx, pre, MmaStep::NotMma));
    } else {
        let inst = lines[pre[0].pc as int]->Inst_inst;
        let r = r_bank(pre);
        let f = f_bank(pre);
        lemma_mma_total(ctx.target_arch, inst, r, f);
        let out = choose|out| mma_sync(ctx.target_arch, inst, r, f, out);
        match out {
            MmaResult::Writes(w) => {
                lemma_mma_commit(lines, ctx, pre, w);
            },
            MmaResult::Unsupported => {
                assert(mma_step(lines, ctx, pre, MmaStep::Unsupported));
                assert forall|post| !mma_step(lines, ctx, pre, MmaStep::Next(post)) by {
                    if mma_step(lines, ctx, pre, MmaStep::Next(post)) {
                        let w = lemma_mma_success(lines, ctx, pre, post);
                        lemma_mma_commit(lines, ctx, pre, w);
                    }
                }
            },
        }
    }
}

/// Recover the joint result for the very instruction fetched by all lanes.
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
    lemma_fragment_coverage(row, col, 0);
    lemma_mma_output(ctx.target_arch, inst, r_bank(pre), f_bank(pre), w, row, col);
    assert(readable(f_bank(pre), lane, c.id));
    lemma_mma_commit(lines, ctx, pre, w);
    assert(spec_current_f(post[lane], d[i]) == Ok(w[lane][i].1 as int));
}

} // verus!
