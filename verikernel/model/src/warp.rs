//! One converged, full-warp BF16 MMA not a scheduler. The caller must supply
//! the actual flat program, one fixed context from its launch (only the common target is
//! used), and the 32 live, participating thread states in physical lane order. Equal PCs
//! alone do not establish participation or convergence at the same dynamic instruction.
//! Neither non-step outcome commits state. Only `NotMma` can defer to another instruction.
//!
//! Read `mma_step` as a predicate over a proposed outcome. To show a particular
//! successor is possible, supply a joint write to `lemma_mma_commit`. To reason
//! about every successor, start with an arbitrary `Next`, recover its write with
//! `lemma_mma_success`, then use `lemma_mma_cell` and `lemma_mma_frame` for
//! changed and preserved state. One successful choice is not a universal bound.
use crate::fragments::*;
use crate::ir::*;
use crate::operational::*;
use vstd::prelude::*;

pub mod descriptor;
pub mod matrix;
pub mod product;
pub mod retirement;
pub mod rounds;
pub mod shuffle;

verus! {

pub ghost enum MmaStep {
    NotMma,
    Unsupported,
    Next(Seq<ThreadState>),
}

// Equal in-range PCs let us fetch once using lane 0. They do not identify
// dynamic visits: two lanes might reach the same PC on different iterations
// of a loop. Nor does the sequence length prove these are distinct live lanes
// in physical order. Those facts must come from outside this predicate.
pub open spec fn warp_ready(lines: Seq<FlatPtxLine>, pre: Seq<ThreadState>) -> bool {
    &&& pre.len() == 32
    &&& pre[0].pc < lines.len()
    &&& forall|l: int|
        0 <= l < 32 ==> {
            &&& #[trigger] pre[l].pc == pre[0].pc
            &&& spec_state_well_formed(pre[l])
        }
}

// Recognize only the synchronous warp variant. This test does not read its
// operands: a missing source can still block a recognized instruction.
pub open spec fn at_mma(lines: Seq<FlatPtxLine>, pre: Seq<ThreadState>) -> bool {
    &&& warp_ready(lines, pre)
    &&& match lines[pre[0].pc as int] {
        FlatPtxLine::Inst { inst } => inst is MmaSyncBf16M16N8K16,
        _ => false,
    }
}

// ThreadState stores mathematical integers. Project initialized 32-bit
// words without wrapping: a value one bit too wide must not become a valid
// source by truncation. lemma_word gives both directions for each slot.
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

pub open spec fn r_bank(pre: Seq<ThreadState>) -> WarpBank {
    Seq::new(pre.len(), |l: int| words(pre[l].r))
}

pub open spec fn f_bank(pre: Seq<ThreadState>) -> WarpBank {
    Seq::new(pre.len(), |l: int| words(pre[l].f))
}

/// The fragment relation has already read *all* sources and requires four distinct D ids.
/// This function only constructs the post-state; its shape recommendations do
/// not establish those facts. For a permitted write at most one test below can
/// match any id, so the order of the tests gives no priority among destinations.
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
/// Failure of `warp_ready` means `Unsupported`, not evidence that a different
/// instruction should execute. For a ready MMA, the only way to be `Unsupported`
/// is for *no* complete write to be possible.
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

} // verus!
