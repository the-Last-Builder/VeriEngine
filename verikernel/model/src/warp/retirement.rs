//! Wait guarantees and register ordering for one aligned warpgroup's dynamic stream.
//! Count a collective once, not once per thread. Participation, operand legality,
//! accumulator values and progress are separate from these guarantees.
use crate::ir::*;
use vstd::prelude::*;

pub mod proxy;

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

// PTX ISA 9.7.17.7, wgmma.fence and wgmma.wait_group. The two banks
// are disjoint. Zero denotes no register (an immediate or unused position).
pub open spec fn r_word(r: Reg32) -> u64 {
    (2 * r.id + 1) as u64
}

pub open spec fn f_word(f: RegF32) -> u64 {
    (2 * f.id + 2) as u64
}

pub open spec fn u_word(src: U32Operand) -> u64 {
    match src {
        U32Operand::Reg { reg } => r_word(reg),
        U32Operand::Imm { .. } => 0,
    }
}

pub open spec fn float_word(src: F32Operand) -> u64 {
    match src {
        F32Operand::Reg { reg } => f_word(reg),
        F32Operand::Bits { .. } => 0,
    }
}

pub open spec fn barrier_word(target: MbarTarget) -> u64 {
    match target {
        MbarTarget::AddrReg { addr } => r_word(addr),
        MbarTarget::StaticRegion { .. } => 0,
    }
}

/// Reads and writes impose the same ordering. Include both alternatives
/// of selects; no value, predicate or alias information is required.
#[verifier::opaque]
pub open spec fn scalar_words(op: KernelInst) -> Option<[u64; 4]> {
    use KernelInst::*;
    match op {
        LoadParamU32 { dst_r, .. } | ReadSpecial { dst_r, .. } | SmemBase { dst_r, .. } => {
            Some([r_word(dst_r), 0, 0, 0])
        },
        MovU32 { dst_r, src_u32 } => Some([r_word(dst_r), u_word(src_u32), 0, 0]),
        MovF32 { dst_f, src_f32 } => Some([f_word(dst_f), float_word(src_f32), 0, 0]),
        AddU32 { dst_r, lhs_r, rhs_u32 }
        | SubU32 { dst_r, lhs_r, rhs_u32 }
        | MulLoU32 { dst_r, lhs_r, rhs_u32 }
        | XorB32 { dst_r, lhs_r, rhs_u32 } => {
            Some([r_word(dst_r), r_word(lhs_r), u_word(rhs_u32), 0])
        },
        MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            Some([r_word(dst_r), r_word(a_r), u_word(b_u32), r_word(c_r)])
        },
        MinU32 { dst_r, lhs_r, rhs_r } => Some([r_word(dst_r), r_word(lhs_r), r_word(rhs_r), 0]),
        ShlB32 { dst_r, src_r, .. }
        | ShrU32 { dst_r, src_r, .. }
        | AndB32 { dst_r, src_r, .. } => Some([r_word(dst_r), r_word(src_r), 0, 0]),
        SelpU32 { dst_r, a_u32, b_u32, .. } => {
            Some([r_word(dst_r), u_word(a_u32), u_word(b_u32), 0])
        },
        CvtU64U32 { src_r, .. } => Some([r_word(src_r), 0, 0, 0]),
        MulWideU32 { lhs_r, rhs_u32, .. } | SetpU32 { lhs_r, rhs_u32, .. } => {
            Some([r_word(lhs_r), u_word(rhs_u32), 0, 0])
        },
        AddRnF32 { dst_f, lhs_f, rhs_f32 } | MulRnF32 { dst_f, lhs_f, rhs_f32 } => {
            Some([f_word(dst_f), f_word(lhs_f), float_word(rhs_f32), 0])
        },
        SubRnF32 { dst_f, lhs_f, rhs_f } | MaxF32 { dst_f, lhs_f, rhs_f } => {
            Some([f_word(dst_f), f_word(lhs_f), f_word(rhs_f), 0])
        },
        FmaRnF32 { dst_f, a_f, b_f, c_f } => {
            Some([f_word(dst_f), f_word(a_f), f_word(b_f), f_word(c_f)])
        },
        SelpF32 { dst_f, a_f32, b_f, .. } => {
            Some([f_word(dst_f), float_word(a_f32), f_word(b_f), 0])
        },
        Ex2ApproxF32 { dst_f, src_f, .. }
        | RcpApproxFtzF32 { dst_f, src_f }
        | ShflSyncBflyF32 { dst_f, src_f, .. } => Some([f_word(dst_f), f_word(src_f), 0, 0]),
        CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => {
            Some([r_word(dst_r), f_word(hi_f), f_word(lo_f), 0])
        },
        LdGlobalF32 { dst_f, .. } | LdGlobalBf16ToF32 { dst_f, .. } => Some(
            [f_word(dst_f), 0, 0, 0],
        ),
        StGlobalF32 { val_f, .. } | StGlobalF32AsBf16 { val_f, .. } => Some(
            [f_word(val_f), 0, 0, 0],
        ),
        MbarrierInit { target, .. }
        | MbarrierArriveExpectTx { target, .. }
        | MbarrierArrive { target } => Some([barrier_word(target), 0, 0, 0]),
        _ => None,
    }
}

/// Array operands are indexed in place, never assumed consecutive. In
/// particular D is accessed in full even when scale_d discards old C.
pub open spec fn word_count(op: KernelInst) -> nat {
    use KernelInst::*;
    match op {
        WgmmaMmaAsyncSsBf16 { d_regs, .. } => d_regs@.len(),
        WgmmaMmaAsyncRsBf16 { d_regs, .. } => d_regs@.len() + 4,
        LdMatrixX4B16 { .. } | StMatrixX4B16 { .. } => 5,
        MmaSyncBf16M16N8K16 { .. } => 14,
        TmaLoadG2S { coords, .. } => coords@.len() + 2,
        TmaStoreS2G { coords, .. } => coords@.len() + 1,
        _ => if scalar_words(op) is Some {
            4
        } else {
            0
        },
    }
}

pub open spec fn register_word(op: KernelInst, j: int) -> u64
    recommends
        0 <= j < word_count(op),
{
    use KernelInst::*;
    match op {
        WgmmaMmaAsyncSsBf16 { d_regs, .. } => f_word(d_regs@[j]),
        WgmmaMmaAsyncRsBf16 { a_r4, d_regs, .. } => {
            if j < 4 {
                r_word(a_r4[j])
            } else {
                f_word(d_regs@[j - 4])
            }
        },
        LdMatrixX4B16 { addr_r, dst_r4, .. } | StMatrixX4B16 { addr_r, vals_r4: dst_r4, .. } => {
            if j == 0 {
                r_word(addr_r)
            } else {
                r_word(dst_r4[j - 1])
            }
        },
        MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => {
            if j < 4 {
                f_word(d_f4[j])
            } else if j < 8 {
                r_word(a_r4[j - 4])
            } else if j < 10 {
                r_word(b_r2[j - 8])
            } else {
                f_word(c_f4[j - 10])
            }
        },
        TmaLoadG2S { dst_smem, mbar, coords, .. } => {
            if j == 0 {
                r_word(dst_smem)
            } else if j == 1 {
                barrier_word(mbar)
            } else {
                r_word(coords@[j - 2])
            }
        },
        TmaStoreS2G { src_smem, coords, .. } => {
            if j == 0 {
                r_word(src_smem)
            } else {
                r_word(coords@[j - 1])
            }
        },
        _ => scalar_words(op)->Some_0[j],
    }
}

/// Reject dynamic register budgeting and the parity polling loop. Unknown
/// instructions cannot silently acquire an empty footprint.
pub open spec fn register_supported(op: KernelInst) -> bool {
    use KernelInst::*;
    match op {
        WgmmaMmaAsyncSsBf16 { d_regs, n_dim, .. }
        | WgmmaMmaAsyncRsBf16 { d_regs, n_dim, .. } => spec_wgmma_bf16_shape(n_dim, d_regs@.len()),
        WgmmaWaitGroup { .. } => valid_wait(op),
        WgmmaFence
        | WgmmaCommitGroup
        | LoadParamU64 { .. }
        | LoadParamTensorMap { .. }
        | OrB64Imm { .. }
        | AddU64 { .. }
        | AddU64Imm { .. }
        | BulkCommitGroup
        | BulkWaitGroup { .. }
        | FenceProxyAsyncSharedCta
        | BarSync
        | FenceMbarrierInitReleaseCluster
        | LdMatrixX4B16 { .. }
        | StMatrixX4B16 { .. }
        | MmaSyncBf16M16N8K16 { .. }
        | TmaLoadG2S { .. }
        | TmaStoreS2G { .. } => true,
        _ => scalar_words(op) is Some,
    }
}

pub open spec fn touches(op: KernelInst, k: u64) -> bool {
    k != 0 && exists|j: int| 0 <= j < word_count(op) && #[trigger] register_word(op, j) == k
}

/// A nonzero shape tag is possible only for accumulator words (even
/// keys) of the two m64nNk16 variants, never for RS input A or scalars.
pub open spec fn accumulator(op: KernelInst, k: u64) -> u32 {
    match op {
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, .. } => if k % 2 == 0 {
            n_dim
        } else {
            0
        },
        _ => 0,
    }
}

pub open spec fn fenced(h: Seq<KernelInst>, after: int) -> bool {
    exists|j: int| after < j < h.len() && 0 <= j && #[trigger] h[j] is WgmmaFence
}

/// Every earlier access to the same word must be ordered. Only another
/// same-shape accumulator access can chain. A wait does not replace the
/// intervening fence, and a fence cannot discharge a pending group.
pub open spec fn ordered_word(h: Seq<KernelInst>, op: KernelInst, k: u64) -> bool {
    forall|i: int|
        0 <= i < h.len() && #[trigger] touches(h[i], k) ==> {
            let chain = accumulator(op, k) != 0 && accumulator(op, k) == accumulator(h[i], k);
            &&& issue(op) ==> chain || fenced(h, i)
            &&& issue(h[i]) ==> chain || guaranteed(h, i)
        }
}

pub open spec fn ordered_next(h: Seq<KernelInst>, op: KernelInst) -> bool {
    &&& register_supported(op)
    &&& issue(op) ==> fenced(h, -1)
    &&& forall|k: u64| #[trigger] touches(op, k) ==> ordered_word(h, op, k)
}

pub open spec fn register_order(h: Seq<KernelInst>) -> bool {
    forall|j: int| 0 <= j < h.len() ==> ordered_next(h.take(j), #[trigger] h[j])
}

pub proof fn lemma_register_order(h: Seq<KernelInst>, op: KernelInst)
    requires
        register_order(h),
        ordered_next(h, op),
    ensures
        register_order(h.push(op)),
{
    let p = h.push(op);
    assert forall|j: int| 0 <= j < p.len() implies ordered_next(p.take(j), #[trigger] p[j]) by {
        if j < h.len() {
            assert(p.take(j) =~= h.take(j));
            assert(p[j] == h[j]);
        } else {
            assert(p.take(j) =~= h);
        }
    }
}

} // verus!
