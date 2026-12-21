//! Wait guarantees and register ordering for one aligned warpgroup's dynamic stream.
//! Count a collective once, not once per thread. Participation, operand legality,
//! accumulator values and progress are separate from these guarantees.
use crate::ir::*;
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
        KernelInst::WgmmaWaitGroup { .. } => wgmma_qualified(op),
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
        F32Operand::Bits { .. } | F32Operand::Rounded { .. } => 0,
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
        | RsqrtApproxFtzF32 { dst_f, src_f }
        | ShflSyncBflyF32 { dst_f, src_f, .. } => Some([f_word(dst_f), f_word(src_f), 0, 0]),
        CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => {
            Some([r_word(dst_r), f_word(hi_f), f_word(lo_f), 0])
        },
        LdGlobalU32 { dst_r, .. } | LdAcquireSysGlobalU32 { dst_r, .. } => {
            Some([r_word(dst_r), 0, 0, 0])
        },
        StGlobalU32 { val_r, .. } | StReleaseSysGlobalU32 { val_r, .. } => {
            Some([r_word(val_r), 0, 0, 0])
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
        WgmmaMmaAsyncSsBf16 { .. } | WgmmaMmaAsyncRsBf16 { .. } | WgmmaWaitGroup { .. } => {
            wgmma_qualified(op)
        },
        WgmmaFence
        | WgmmaCommitGroup
        | LoadParamU64 { .. }
        | LdGlobalU64 { .. }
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

} // verus!
/// One resolved 16-byte row of one CTA. Index the full executed instruction
/// stream of each warp, not just its memory operations. The physical round
/// also counts control steps, so it need not equal the instruction index.
pub mod proxy {
    use super::*;
    use crate::satisfaction::grouped::barrier;

    verus! {

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Site {
    pub warp: usize,
    pub round: usize,
    pub pc: usize,
    pub generation: usize,
    pub index: usize,
}

/// The consumer supplies the actual aligned row starts attempted at each
/// instruction, before any test of initialization, success or data values.
pub ghost struct History {
    pub ops: Seq<KernelInst>,
    pub sites: Seq<Site>,
    pub rows: Seq<Set<u32>>,
}

pub open spec fn at(h: History, s: Site) -> bool {
    &&& s.index < h.ops.len() && s.index < h.sites.len()
    &&& h.sites[s.index as int] == s
}

pub open spec fn op(hs: Seq<History>, s: Site) -> KernelInst {
    hs[s.warp as int].ops[s.index as int]
}

pub open spec fn attempted(hs: Seq<History>, a: u32, s: Site) -> bool {
    &&& s.warp < hs.len() && at(hs[s.warp as int], s)
    &&& s.index < hs[s.warp as int].rows.len()
    &&& hs[s.warp as int].rows[s.index as int].contains(a)
}

pub open spec fn arrival(h: History, b: Site) -> bool {
    at(h, b) && h.ops[b.index as int] is BarSync
}

pub open spec fn joined(h: History, g: int, k: usize, pc: usize) -> bool {
    exists|b: Site| #[trigger] arrival(h, b) && b.warp == g && b.generation == k && b.pc == pc
}

pub open spec fn rendezvous(hs: Seq<History>, k: usize, pc: usize) -> bool {
    &&& 1 <= hs.len() <= 32
    &&& forall|g: int| 0 <= g < hs.len() ==> joined(#[trigger] hs[g], g, k, pc)
}

pub open spec fn before(s: Site, t: Site) -> bool {
    s.warp == t.warp && s.generation == t.generation && s.index < t.index && s.round < t.round
}

pub open spec fn published(hs: Seq<History>, w: Site) -> bool {
    exists|f: Site, b: Site|
        #![trigger at(hs[w.warp as int], f), arrival(hs[w.warp as int], b)]
        before(w, f) && before(f, b) && at(hs[w.warp as int], f) && op(
            hs,
            f,
        ) is FenceProxyAsyncSharedCta && arrival(hs[w.warp as int], b) && rendezvous(
            hs,
            w.generation,
            b.pc,
        )
}

/// The witnessing wait must be in the issuing stream, no later than this
/// generation's arrival. BarSync itself cannot witness `guaranteed`.
pub open spec fn finished(hs: Seq<History>, r: Site) -> bool {
    exists|b: Site| #[trigger]
        arrival(hs[r.warp as int], b) && before(r, b) && rendezvous(hs, r.generation, b.pc)
            && guaranteed(hs[r.warp as int].ops.take(b.index + 1), r.index as int)
}

pub open spec fn writes(hs: Seq<History>, s: Site) -> bool {
    op(hs, s) is StMatrixX4B16
}

/// Select by physical order first; an older published writer cannot rescue
/// a more recent unproxied store, even if both write identical bytes.
pub open spec fn latest(hs: Seq<History>, past: Seq<Site>, w: Site) -> bool {
    &&& writes(hs, w)
    &&& exists|i: int|
        0 <= i < past.len() && #[trigger] past[i] == w && forall|j: int|
            i < j < past.len() ==> !writes(hs, #[trigger] past[j])
}

pub open spec fn source(hs: Seq<History>, past: Seq<Site>, r: Site, w: Site) -> bool {
    &&& latest(hs, past, w) && w.generation < r.generation
    &&& issue(op(hs, r)) ==> published(hs, w)
}

pub open spec fn ordered(hs: Seq<History>, past: Seq<Site>, s: Site) -> bool {
    if writes(hs, s) {
        forall|j: int|
            0 <= j < past.len() ==> {
                let p = #[trigger] past[j];
                &&& p.generation < s.generation
                &&& issue(op(hs, p)) ==> finished(hs, p)
            }
    } else {
        &&& op(hs, s) is LdMatrixX4B16 || issue(op(hs, s))
        &&& exists|w: Site| #[trigger] source(hs, past, s, w)
        &&& forall|j: int|
            0 <= j < past.len() && writes(hs, #[trigger] past[j]) ==> past[j].generation
                < s.generation
    }
}

/// `events` is the projection of the attempted history onto this row in
/// service order, not a list of successful loads. A consumer must prove
/// completeness of that projection and the address and barrier facts.
pub open spec fn safe(hs: Seq<History>, a: u32, events: Seq<Site>) -> bool {
    &&& a % 16 == 0
    &&& forall|i: int|
        0 <= i < events.len() ==> {
            let s = #[trigger] events[i];
            &&& attempted(hs, a, s) && ordered(hs, events.take(i), s)
        }
}

} // verus!
    /// Row visibility over physical attempts, independent of any replay order.
pub mod visibility {
        use super::*;

        verus! {

/// Select the last store before the reader's generation without filtering
/// by publication. Even an identical overwrite displaces an older store.
pub open spec fn last_writer(hs: Seq<History>, a: u32, r: Site, w: Site) -> bool {
    &&& attempted(hs, a, w) && writes(hs, w) && w.generation < r.generation
    &&& forall|t: Site| #[trigger]
        attempted(hs, a, t) && writes(hs, t) && t.generation < r.generation && t != w
            ==> t.generation < w.generation
}

pub open spec fn visible(hs: Seq<History>, a: u32, s: Site) -> bool {
    &&& attempted(hs, a, s)
    &&& forall|t: Site| #[trigger]
        attempted(hs, a, t) && t != s && (writes(hs, s) || writes(hs, t)) ==> t.generation
            != s.generation
    &&& if writes(hs, s) {
        forall|r: Site| #[trigger]
            attempted(hs, a, r) && r.generation < s.generation && issue(op(hs, r)) ==> finished(
                hs,
                r,
            )
    } else {
        &&& op(hs, s) is LdMatrixX4B16 || issue(op(hs, s))
        &&& exists|w: Site| #[trigger]
            last_writer(hs, a, s, w) && (issue(op(hs, s)) ==> published(hs, w))
    }
}

pub open spec fn ordered_rows(hs: Seq<History>) -> bool {
    forall|a: u32, s: Site| #[trigger] attempted(hs, a, s) ==> a % 16 == 0 && visible(hs, a, s)
}

} // verus!
    }
}
