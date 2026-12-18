//! Wait guarantees for one aligned warpgroup's dynamic instruction stream.
//! Count a collective once, not once per thread. Participation, operand legality,
//! accumulator chaining and progress are separate from this guarantee.
use crate::ir::{KernelInst, WGMMA_MAX_PENDING};
use vstd::prelude::*;

verus! {

pub open spec fn issue(op: KernelInst) -> bool {
    op is WgmmaMmaAsyncSsBf16 || op is WgmmaMmaAsyncRsBf16
}

pub open spec fn issued(h: Seq<KernelInst>, i: int) -> bool {
    0 <= i < h.len() && issue(h[i])
}

pub open spec fn valid_wait(op: KernelInst) -> bool {
    match op {
        KernelInst::WgmmaWaitGroup { max_pending } => max_pending <= WGMMA_MAX_PENDING,
        _ => true,
    }
}

/// Count commit instructions, including commits with no operations.
pub open spec fn commits(h: Seq<KernelInst>) -> nat
    decreases h.len(),
{
    if h.len() == 0 {
        0
    } else {
        commits(h.drop_last()) + if h.last() is WgmmaCommitGroup {
            1nat
        } else {
            0nat
        }
    }
}

pub open spec fn open_issue(h: Seq<KernelInst>, i: int) -> bool {
    issued(h, i) && commits(h.subrange(i + 1, h.len() as int)) == 0
}

/// The first commit strictly between i and w batches i. Every subsequent
/// commit in this interval puts one more group behind it, even if empty.
/// The group is outside the last N exactly when the interval has > N commits.
pub open spec fn covers(h: Seq<KernelInst>, i: int, w: int) -> bool {
    &&& issued(h, i)
    &&& i < w < h.len()
    &&& match h[w] {
        KernelInst::WgmmaWaitGroup { max_pending } => {
            valid_wait(h[w]) && commits(h.subrange(i + 1, w)) > max_pending
        },
        _ => false,
    }
}

pub open spec fn guaranteed(h: Seq<KernelInst>, i: int) -> bool {
    exists|w: int| #[trigger] covers(h, i, w)
}

/// One-based ordinal of the next commit as of the issue, even if still open.
pub open spec fn ticket(h: Seq<KernelInst>, i: int) -> nat {
    commits(h.take(i)) + 1
}

pub proof fn lemma_push(h: Seq<KernelInst>, op: KernelInst)
    ensures
        commits(h.push(op)) == commits(h) + if op is WgmmaCommitGroup {
            1nat
        } else {
            0nat
        },
        h.push(op).take(h.len() as int) == h,
{
    assert(h.push(op).drop_last() =~= h);
    assert(h.push(op).take(h.len() as int) =~= h);
}

/// The entire open batch shares the ordinal of the next commit. Once
/// committed, the interval counts its group and all younger groups.
pub proof fn lemma_group(h: Seq<KernelInst>, i: int)
    requires
        issued(h, i),
    ensures
        commits(h) + 1 == ticket(h, i) + commits(h.subrange(i + 1, h.len() as int)),
        open_issue(h, i) <==> ticket(h, i) == commits(h) + 1,
    decreases h.len(),
{
    let p = h.drop_last();
    let tail = h.subrange(i + 1, h.len() as int);
    if i == h.len() - 1 {
        assert(h.take(i) =~= p);
        assert(tail.len() == 0);
        assert(h.last() == h[i]);
    } else {
        assert(p[i] == h[i]);
        lemma_group(p, i);
        assert(p.take(i) =~= h.take(i));
        assert(tail.drop_last() =~= p.subrange(i + 1, p.len() as int));
        assert(tail.last() == h.last());
    }
}

/// Past wait witnesses cannot change as the group history grows.
pub proof fn lemma_extend(h: Seq<KernelInst>, i: int, op: KernelInst)
    requires
        issued(h, i),
        valid_wait(op),
    ensures
        issued(h.push(op), i),
        ticket(h.push(op), i) == ticket(h, i),
        guaranteed(h.push(op), i) <==> guaranteed(h, i) || match op {
            KernelInst::WgmmaWaitGroup { max_pending } => ticket(h, i) + max_pending <= commits(h),
            _ => false,
        },
{
    let next = h.push(op);
    let end = h.len() as int;
    assert(next.take(i) =~= h.take(i));
    assert forall|w: int| i < w < end implies (#[trigger] covers(next, i, w) <==> covers(
        h,
        i,
        w,
    )) by {
        assert(next.subrange(i + 1, w) =~= h.subrange(i + 1, w));
    }
    assert(guaranteed(next, i) <==> guaranteed(h, i) || covers(next, i, end)) by {
        if guaranteed(next, i) {
            let w = choose|w: int| covers(next, i, w);
            if w < end {
                assert(covers(h, i, w));
            }
        }
        if guaranteed(h, i) {
            let w = choose|w: int| covers(h, i, w);
            assert(covers(next, i, w));
        }
    }
    assert(next.subrange(i + 1, end) =~= h.subrange(i + 1, end));
    lemma_group(h, i);
}

} // verus!
