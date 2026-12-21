//! Feed one accepted instruction per dynamic warpgroup event. Keep tickets
//! with their issuing stream; a ticket denotes a batch, not an issue identity.
use crate::model_proofs::warp_retirement::retirement::*;
use verikernel_format::emit::wgmma_bf16_shape;
use verikernel_model::ir::*;
use verikernel_model::warp::retirement::*;
use vstd::prelude::*;

pub mod proxy;

verus! {

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Ticket {
    group: u64,
}

impl Ticket {
    pub closed spec fn number(self) -> nat {
        self.group as nat
    }

    pub open spec fn labels(self, h: Seq<KernelInst>, i: int) -> bool {
        issued(h, i) && self.number() == ticket(h, i)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidWait,
    CounterOverflow,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Retirement {
    committed: u64,
    released: u64,
    // Greatest issued ticket, zero if none. Trailing empty groups don't matter at exit.
    latest: u64,
}

impl Retirement {
    pub closed spec fn represents(self, h: Seq<KernelInst>) -> bool {
        &&& self.committed == commits(h)
        &&& self.released <= self.committed
        &&& self.latest <= self.committed + 1
        &&& forall|i: int| 0 <= i < h.len() ==> valid_wait(#[trigger] h[i])
        &&& self.latest == 0 || exists|i: int| #[trigger]
            issued(h, i) && ticket(h, i) == self.latest
        &&& forall|i: int| #[trigger]
            issued(h, i) ==> {
                &&& ticket(h, i) <= self.latest
                &&& (ticket(h, i) <= self.released <==> guaranteed(h, i))
            }
    }

    pub fn empty() -> (state: Self)
        ensures
            state.represents(Seq::empty()),
    {
        Retirement { committed: 0, released: 0, latest: 0 }
    }

    pub fn complete(self, t: Ticket) -> (done: bool)
        ensures
            forall|h: Seq<KernelInst>, i: int|
                self.represents(h) && #[trigger] t.labels(h, i) ==> (done <==> guaranteed(h, i)),
    {
        t.group <= self.released
    }

    pub fn drained(self) -> (done: bool)
        ensures
            forall|h: Seq<KernelInst>| #[trigger]
                self.represents(h) ==> (done <==> forall|i: int| #[trigger]
                    issued(h, i) ==> guaranteed(h, i)),
    {
        self.latest <= self.released
    }

    pub fn has_open(self) -> (open: bool)
        ensures
            forall|h: Seq<KernelInst>| #[trigger]
                self.represents(h) ==> (open <==> exists|i: int| #[trigger] open_issue(h, i)),
    {
        proof {
            assert forall|h: Seq<KernelInst>| #[trigger] self.represents(h) implies (self.latest
                > self.committed <==> exists|i: int| #[trigger] open_issue(h, i)) by {
                if self.latest > self.committed {
                    let i = choose|i: int| issued(h, i) && ticket(h, i) == self.latest;
                    lemma_group(h, i);
                    assert(open_issue(h, i));
                } else if exists|i: int| #[trigger] open_issue(h, i) {
                    let i = choose|i: int| open_issue(h, i);
                    lemma_group(h, i);
                }
            }
        }
        self.latest > self.committed
    }

    proof fn lemma_advance(self, h: Seq<KernelInst>, op: KernelInst, next: Self)
        requires
            self.represents(h),
            valid_wait(op),
            next.committed == self.committed + if op is WgmmaCommitGroup {
                1int
            } else {
                0int
            },
            next.latest == if issue(op) {
                self.committed + 1
            } else {
                self.latest as int
            },
            next.released == match op {
                KernelInst::WgmmaWaitGroup { max_pending } => {
                    if self.committed - max_pending > self.released {
                        self.committed - max_pending
                    } else {
                        self.released as int
                    }
                },
                _ => self.released as int,
            },
        ensures
            next.represents(h.push(op)),
    {
        lemma_push(h, op);
        let p = h.push(op);
        let end = h.len() as int;
        assert forall|i: int| 0 <= i < p.len() implies valid_wait(#[trigger] p[i]) by {
            if i < end {
                assert(p[i] == h[i]);
            }
        }
        if issue(op) {
            assert(issued(p, end) && ticket(p, end) == next.latest);
        } else if self.latest != 0 {
            let i = choose|i: int| issued(h, i) && ticket(h, i) == self.latest;
            lemma_extend(h, i, op);
            assert(issued(p, i) && ticket(p, i) == next.latest);
        }
        assert forall|i: int| #[trigger] issued(p, i) implies {
            &&& ticket(p, i) <= next.latest
            &&& (ticket(p, i) <= next.released <==> guaranteed(p, i))
        } by {
            if i == end {
                assert(issue(op));
                assert(ticket(p, i) == self.committed + 1);
                assert(!guaranteed(p, i));
            } else {
                assert(issued(h, i));
                assert(ticket(h, i) <= self.latest);
                assert(ticket(h, i) <= self.released <==> guaranteed(h, i));
                lemma_extend(h, i, op);
            }
        }
    }

    /// No log is kept. Overflow stops replay instead of reusing an old label.
    pub fn advance(self, op: &KernelInst) -> (out: Result<(Self, Option<Ticket>), Error>)
        ensures
            (out == Err(Error::InvalidWait) <==> !valid_wait(*op)),
            forall|h: Seq<KernelInst>| #[trigger]
                self.represents(h) ==> (out == Err(Error::CounterOverflow) <==> (issue(*op)
                    || *op is WgmmaCommitGroup) && commits(h) == u64::MAX),
            out is Ok ==> {
                let (next, label) = out->Ok_0;
                &&& (label is Some <==> issue(*op))
                &&& forall|h: Seq<KernelInst>| #[trigger]
                    self.represents(h) ==> {
                        &&& next.represents(h.push(*op))
                        &&& label is Some ==> label->Some_0.labels(h.push(*op), h.len() as int)
                    }
            },
    {
        let mut next = self;
        let mut label = None;
        match op {
            KernelInst::WgmmaMmaAsyncSsBf16 { .. } | KernelInst::WgmmaMmaAsyncRsBf16 { .. } => {
                if self.committed == u64::MAX {
                    return Err(Error::CounterOverflow);
                }
                next.latest = self.committed + 1;
                label = Some(Ticket { group: next.latest });
            },
            KernelInst::WgmmaCommitGroup => {
                if self.committed == u64::MAX {
                    return Err(Error::CounterOverflow);
                }
                next.committed = self.committed + 1;
            },
            KernelInst::WgmmaWaitGroup { max_pending } => {
                if *max_pending > WGMMA_MAX_PENDING {
                    return Err(Error::InvalidWait);
                }
                let n = *max_pending as u64;
                if self.committed > n && self.committed - n > self.released {
                    next.released = self.committed - n;
                }
            },
            _ => {},
        }
        proof {
            assert forall|h: Seq<KernelInst>| #[trigger] self.represents(h) implies {
                &&& next.represents(h.push(*op))
                &&& label is Some ==> label->Some_0.labels(h.push(*op), h.len() as int)
            } by {
                self.lemma_advance(h, *op, next);
                lemma_push(h, *op);
            }
        }
        Ok((next, label))
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RegisterError {
    Clock(Error),
    Unsupported,
    InvalidShape,
    RegisterLimit,
    FenceOverflow,
    MissingFence,
    MissingWait,
}

fn r(reg: Reg32) -> (k: u64)
    ensures
        k == r_word(reg),
{
    2 * reg.id as u64 + 1
}

fn f(reg: RegF32) -> (k: u64)
    ensures
        k == f_word(reg),
{
    2 * reg.id as u64 + 2
}

fn u(src: U32Operand) -> (k: u64)
    ensures
        k == u_word(src),
{
    match src {
        U32Operand::Reg { reg } => r(reg),
        U32Operand::Imm { .. } => 0,
    }
}

fn float(src: F32Operand) -> (k: u64)
    ensures
        k == float_word(src),
{
    match src {
        F32Operand::Reg { reg } => f(reg),
        F32Operand::Bits { .. } | F32Operand::Rounded { .. } => 0,
    }
}

fn barrier(target: MbarTarget) -> (k: u64)
    ensures
        k == barrier_word(target),
{
    match target {
        MbarTarget::AddrReg { addr } => r(addr),
        MbarTarget::StaticRegion { .. } => 0,
    }
}

fn scalar(op: &KernelInst) -> (words: Option<[u64; 4]>)
    ensures
        words == scalar_words(*op),
{
    use KernelInst::*;
    proof {
        reveal(scalar_words);
    }
    match op {
        LoadParamU32 { dst_r, .. } | ReadSpecial { dst_r, .. } | SmemBase { dst_r, .. } => {
            Some([r(*dst_r), 0, 0, 0])
        },
        MovU32 { dst_r, src_u32 } => Some([r(*dst_r), u(*src_u32), 0, 0]),
        MovF32 { dst_f, src_f32 } => Some([f(*dst_f), float(*src_f32), 0, 0]),
        AddU32 { dst_r, lhs_r, rhs_u32 }
        | SubU32 { dst_r, lhs_r, rhs_u32 }
        | MulLoU32 { dst_r, lhs_r, rhs_u32 }
        | XorB32 { dst_r, lhs_r, rhs_u32 } => Some([r(*dst_r), r(*lhs_r), u(*rhs_u32), 0]),
        MadLoU32 { dst_r, a_r, b_u32, c_r } => Some([r(*dst_r), r(*a_r), u(*b_u32), r(*c_r)]),
        MinU32 { dst_r, lhs_r, rhs_r } => Some([r(*dst_r), r(*lhs_r), r(*rhs_r), 0]),
        ShlB32 { dst_r, src_r, .. }
        | ShrU32 { dst_r, src_r, .. }
        | AndB32 { dst_r, src_r, .. } => Some([r(*dst_r), r(*src_r), 0, 0]),
        SelpU32 { dst_r, a_u32, b_u32, .. } => Some([r(*dst_r), u(*a_u32), u(*b_u32), 0]),
        CvtU64U32 { src_r, .. } => Some([r(*src_r), 0, 0, 0]),
        MulWideU32 { lhs_r, rhs_u32, .. } | SetpU32 { lhs_r, rhs_u32, .. } => {
            Some([r(*lhs_r), u(*rhs_u32), 0, 0])
        },
        AddRnF32 { dst_f, lhs_f, rhs_f32 } | MulRnF32 { dst_f, lhs_f, rhs_f32 } => {
            Some([f(*dst_f), f(*lhs_f), float(*rhs_f32), 0])
        },
        SubRnF32 { dst_f, lhs_f, rhs_f } | MaxF32 { dst_f, lhs_f, rhs_f } => {
            Some([f(*dst_f), f(*lhs_f), f(*rhs_f), 0])
        },
        FmaRnF32 { dst_f, a_f, b_f, c_f } => Some([f(*dst_f), f(*a_f), f(*b_f), f(*c_f)]),
        SelpF32 { dst_f, a_f32, b_f, .. } => Some([f(*dst_f), float(*a_f32), f(*b_f), 0]),
        Ex2ApproxF32 { dst_f, src_f, .. }
        | RcpApproxFtzF32 { dst_f, src_f }
        | RsqrtApproxFtzF32 { dst_f, src_f }
        | ShflSyncBflyF32 { dst_f, src_f, .. } => Some([f(*dst_f), f(*src_f), 0, 0]),
        CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => Some([r(*dst_r), f(*hi_f), f(*lo_f), 0]),
        LdGlobalF32 { dst_f, .. } | LdGlobalBf16ToF32 { dst_f, .. } => Some([f(*dst_f), 0, 0, 0]),
        StGlobalF32 { val_f, .. } | StGlobalF32AsBf16 { val_f, .. } => Some([f(*val_f), 0, 0, 0]),
        LdGlobalU32 { dst_r, .. } | LdAcquireSysGlobalU32 { dst_r, .. } => {
            Some([r(*dst_r), 0, 0, 0])
        },
        StGlobalU32 { val_r, .. } | StReleaseSysGlobalU32 { val_r, .. } => {
            Some([r(*val_r), 0, 0, 0])
        },
        MbarrierInit { target, .. }
        | MbarrierArriveExpectTx { target, .. }
        | MbarrierArrive { target } => Some([barrier(*target), 0, 0, 0]),
        _ => None,
    }
}

// Cache small scalar footprints, but borrow arrays from the instruction.
struct Operands {
    fixed: [u64; 4],
    count: usize,
    width: u32,
}

impl Operands {
    spec fn describes(self, op: KernelInst) -> bool {
        &&& self.count == word_count(op)
        &&& scalar_words(op) is Some ==> self.fixed == scalar_words(op)->Some_0
        &&& forall|k: u64| #[trigger]
            accumulator(op, k) == if k % 2 == 0 {
                self.width
            } else {
                0
            }
    }

    fn decode(op: &KernelInst) -> (out: Result<Self, RegisterError>)
        requires
            valid_wait(*op),
        ensures
            out is Ok ==> register_supported(*op) && out->Ok_0.describes(*op),
    {
        use KernelInst::*;
        proof {
            reveal(scalar_words);
        }
        let mut width = 0;
        let mut fixed = [0;4];
        let count = match op {
            WgmmaMmaAsyncSsBf16 { d_regs, n_dim, .. }
            | WgmmaMmaAsyncRsBf16 { d_regs, n_dim, .. } => {
                if !wgmma_bf16_shape(*n_dim, d_regs.len()) {
                    return Err(RegisterError::InvalidShape);
                }
                width = *n_dim;
                if matches!(op, WgmmaMmaAsyncRsBf16 { .. }) {
                    d_regs.len() + 4
                } else {
                    d_regs.len()
                }
            },
            LdMatrixX4B16 { .. } | StMatrixX4B16 { .. } => 5,
            MmaSyncBf16M16N8K16 { .. } => 14,
            TmaLoadG2S { coords, .. } | TmaStoreS2G { coords, .. } => {
                if coords.len() > usize::MAX - 2 {
                    return Err(RegisterError::Unsupported);
                }
                if matches!(op, TmaLoadG2S { .. }) {
                    coords.len() + 2
                } else {
                    coords.len() + 1
                }
            },
            WgmmaWaitGroup { .. }
            | WgmmaFence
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
            | FenceMbarrierInitReleaseCluster => 0,
            _ => {
                let Some(words) = scalar(op) else {
                    return Err(RegisterError::Unsupported);
                };
                fixed = words;
                4
            },
        };
        Ok(Operands { fixed, count, width })
    }

    fn word(&self, op: &KernelInst, j: usize) -> (k: u64)
        requires
            self.describes(*op),
            j < self.count,
        ensures
            k == register_word(*op, j as int),
    {
        use KernelInst::*;
        match op {
            WgmmaMmaAsyncSsBf16 { d_regs, .. } => f(d_regs[j]),
            WgmmaMmaAsyncRsBf16 { a_r4, d_regs, .. } => {
                if j < 4 {
                    r(a_r4[j])
                } else {
                    f(d_regs[j - 4])
                }
            },
            LdMatrixX4B16 { addr_r, dst_r4, .. }
            | StMatrixX4B16 { addr_r, vals_r4: dst_r4, .. } => {
                if j == 0 {
                    r(*addr_r)
                } else {
                    r(dst_r4[j - 1])
                }
            },
            MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => {
                if j < 4 {
                    f(d_f4[j])
                } else if j < 8 {
                    r(a_r4[j - 4])
                } else if j < 10 {
                    r(b_r2[j - 8])
                } else {
                    f(c_f4[j - 10])
                }
            },
            TmaLoadG2S { dst_smem, mbar, coords, .. } => {
                if j == 0 {
                    r(*dst_smem)
                } else if j == 1 {
                    barrier(*mbar)
                } else {
                    r(coords[j - 2])
                }
            },
            TmaStoreS2G { src_smem, coords, .. } => {
                if j == 0 {
                    r(*src_smem)
                } else {
                    r(coords[j - 1])
                }
            },
            _ => self.fixed[j],
        }
    }
}

// One stamp summarizes *all* earlier accesses still needing ordering.
// group=0 means a regular access; width=0 disables chaining (including A).
#[derive(Copy, Clone)]
struct Stamp {
    epoch: u64,
    group: u64,
    width: u32,
}

spec fn lookup(bank: Seq<Stamp>, k: u64) -> Stamp {
    if k < bank.len() {
        bank[k as int]
    } else {
        Stamp { epoch: 0, group: 0, width: 0 }
    }
}

impl Stamp {
    spec fn tracks(self, h: Seq<KernelInst>, k: u64, epoch: u64) -> bool {
        &&& self.epoch <= epoch
        &&& forall|i: int|
            0 <= i < h.len() && #[trigger] touches(h[i], k) ==> {
                // A regular access after a wait can supersede an unfenced
                // issue. It disables chaining for every earlier access.
                &&& !fenced(h, i) ==> self.epoch == epoch && (self.width == 0 || self.width
                    == accumulator(h[i], k))
                &&& issue(h[i]) && !guaranteed(h, i) ==> self.group >= ticket(h, i) && self.width
                    == accumulator(h[i], k)
            }
    }

    spec fn permits(self, op: KernelInst, k: u64, epoch: u64, released: u64) -> bool {
        (self.width != 0 && self.width == accumulator(op, k)) || (self.group <= released && (!issue(
            op,
        ) || self.epoch < epoch))
    }

    proof fn lemma_access(
        self,
        h: Seq<KernelInst>,
        k: u64,
        epoch: u64,
        clock: Retirement,
        op: KernelInst,
    )
        requires
            clock.represents(h),
            self.tracks(h, k, epoch),
            self.permits(op, k, epoch, clock.released),
        ensures
            ordered_word(h, op, k),
    {
        assert forall|i: int| 0 <= i < h.len() && #[trigger] touches(h[i], k) implies {
            let chain = accumulator(op, k) != 0 && accumulator(op, k) == accumulator(h[i], k);
            &&& issue(op) ==> chain || fenced(h, i)
            &&& issue(h[i]) ==> chain || guaranteed(h, i)
        } by {
            if issue(h[i]) {
                assert(issued(h, i));
                assert(guaranteed(h, i) <==> ticket(h, i) <= clock.released);
            }
        }
    }

    proof fn lemma_stamp(
        self,
        h: Seq<KernelInst>,
        k: u64,
        epoch: u64,
        next_epoch: u64,
        op: KernelInst,
        next: Stamp,
    )
        requires
            self.tracks(h, k, epoch),
            valid_wait(op),
            touches(op, k) ==> ordered_word(h, op, k),
            next_epoch == if op is WgmmaFence {
                epoch + 1
            } else {
                epoch as int
            },
            touches(op, k) ==> next.epoch == next_epoch && next.width == accumulator(op, k) && (
            issue(op) ==> next.group == commits(h) + 1),
            !touches(op, k) ==> next == self,
        ensures
            next.tracks(h.push(op), k, next_epoch),
    {
        let p = h.push(op);
        lemma_push(h, op);
        assert forall|i: int| 0 <= i < p.len() && #[trigger] touches(p[i], k) implies {
            &&& !fenced(p, i) ==> next.epoch == next_epoch && (next.width == 0 || next.width
                == accumulator(p[i], k))
            &&& issue(p[i]) && !guaranteed(p, i) ==> next.group >= ticket(p, i) && next.width
                == accumulator(p[i], k)
        } by {
            if i == h.len() {
                assert(touches(op, k));
            } else {
                assert(touches(h[i], k));
                if fenced(h, i) {
                    let j = choose|j: int| i < j < h.len() && 0 <= j && h[j] is WgmmaFence;
                    assert(p[j] is WgmmaFence);
                    assert(fenced(p, i));
                }
                if op is WgmmaFence {
                    assert(p[h.len() as int] is WgmmaFence);
                    assert(fenced(p, i));
                }
                if issue(h[i]) {
                    lemma_extend(h, i, op);
                    lemma_group(h, i);
                }
                if touches(op, k) && (!fenced(p, i) && issue(op) || issue(h[i]) && !guaranteed(
                    p,
                    i,
                )) {
                    assert(accumulator(op, k) != 0 && accumulator(op, k) == accumulator(h[i], k));
                    assert(issue(op));
                }
            }
        }
    }
}

spec fn seen(op: KernelInst, end: int, k: u64) -> bool {
    k != 0 && exists|i: int| 0 <= i < end && #[trigger] register_word(op, i) == k
}

proof fn lemma_seen(op: KernelInst, j: int, k: u64)
    requires
        0 <= j < word_count(op),
    ensures
        seen(op, j + 1, k) <==> seen(op, j, k) || (k != 0 && register_word(op, j) == k),
{
    if seen(op, j + 1, k) {
        let i = choose|i: int| 0 <= i < j + 1 && register_word(op, i) == k;
        if i != j {
            assert(seen(op, j, k));
        }
    }
    if seen(op, j, k) {
        let i = choose|i: int| 0 <= i < j && register_word(op, i) == k;
        assert(seen(op, j + 1, k));
    }
}

/// Per aligned warpgroup. Advance once per dynamic instruction, including
/// all ordinary instructions, in stream order. Discard an error path; it
/// is not evidence for a skipped event or a kernel violation. The clock
/// and returned tickets are shared with memory-lifetime consumers.
///
/// Only checks register ordering, not participation, progress, values,
/// legal operand routing or exit drain. Use the separate operand/launch
/// checks and `clock().drained()` where those obligations are needed.
pub struct RegisterStream {
    clock: Retirement,
    epoch: u64,
    bank: Vec<Stamp>,
}

impl RegisterStream {
    pub closed spec fn represents(&self, h: Seq<KernelInst>) -> bool {
        &&& self.clock.represents(h)
        &&& register_order(h)
        &&& self.epoch != 0 ==> fenced(h, -1)
        &&& forall|k: u64| #[trigger] lookup(self.bank@, k).tracks(h, k, self.epoch)
    }

    pub fn empty() -> (s: Self)
        ensures
            s.represents(Seq::empty()),
    {
        RegisterStream { clock: Retirement::empty(), epoch: 0, bank: Vec::new() }
    }

    pub fn clock(&self) -> (clock: Retirement)
        ensures
            forall|h: Seq<KernelInst>| #[trigger] self.represents(h) ==> clock.represents(h),
    {
        self.clock
    }

    spec fn ready(&self, op: KernelInst, k: u64) -> bool {
        k == 0 || lookup(self.bank@, k).permits(op, k, self.epoch, self.clock.released)
    }

    // Check against one snapshot: a repeated source within this instruction
    // must not be mistaken for a second issue. No mutation on a late hazard.
    fn check(&self, op: &KernelInst, words: &Operands, issuing: bool) -> (out: Result<
        usize,
        RegisterError,
    >)
        requires
            words.describes(*op),
            issuing == issue(*op),
        ensures
            out is Ok ==> forall|k: u64| #[trigger]
                touches(*op, k) ==> self.ready(*op, k) && k < out->Ok_0,
    {
        let mut max = 0usize;
        let mut j = 0usize;
        while j < words.count
            invariant
                words.describes(*op),
                issuing == issue(*op),
                j <= words.count,
                forall|i: int|
                    0 <= i < j ==> {
                        let k = #[trigger] register_word(*op, i);
                        &&& self.ready(*op, k)
                        &&& k == 0 || k < max
                    },
            decreases words.count - j,
        {
            let k = words.word(op, j);
            if k != 0 {
                // The IR admits at most 4096 words in each typed bank.
                if k > 8192 {
                    return Err(RegisterError::RegisterLimit);
                }
                let idx = k as usize;
                if idx >= max {
                    max = idx + 1;
                }
                if idx < self.bank.len() {
                    let s = self.bank[idx];
                    let chain = s.width != 0 && k % 2 == 0 && s.width == words.width;
                    if !chain {
                        if s.group > self.clock.released {
                            return Err(RegisterError::MissingWait);
                        }
                        if issuing && s.epoch >= self.epoch {
                            return Err(RegisterError::MissingFence);
                        }
                    }
                } else if issuing && self.epoch == 0 {
                    return Err(RegisterError::MissingFence);
                }
                assert(self.ready(*op, k));
            }
            j += 1;
        }
        proof {
            assert forall|k: u64| #[trigger] touches(*op, k) implies self.ready(*op, k) && k
                < max by {
                let i = choose|i: int| 0 <= i < word_count(*op) && register_word(*op, i) == k;
            }
        }
        Ok(max)
    }

    fn record(&mut self, op: &KernelInst, words: &Operands, size: usize, group: u64)
        requires
            words.describes(*op),
            forall|k: u64| #[trigger] touches(*op, k) ==> k < size,
        ensures
            final(self).clock == old(self).clock,
            final(self).epoch == old(self).epoch,
            forall|k: u64| #[trigger]
                lookup(final(self).bank@, k) == if touches(*op, k) {
                    Stamp { epoch: old(self).epoch, group, width: accumulator(*op, k) }
                } else {
                    lookup(old(self).bank@, k)
                },
    {
        while self.bank.len() < size
            invariant
                self.clock == old(self).clock,
                self.epoch == old(self).epoch,
                forall|k: u64| #[trigger] lookup(self.bank@, k) == lookup(old(self).bank@, k),
            decreases size - self.bank.len(),
        {
            let ghost before = self.bank@;
            self.bank.push(Stamp { epoch: 0, group: 0, width: 0 });
            assert forall|k: u64| #[trigger]
                lookup(self.bank@, k) == lookup(old(self).bank@, k) by {
                assert(lookup(before, k) == lookup(old(self).bank@, k));
            }
        }
        let mut j = 0usize;
        while j < words.count
            invariant
                j <= words.count,
                self.clock == old(self).clock,
                self.epoch == old(self).epoch,
                self.bank.len() >= size,
                words.describes(*op),
                forall|k: u64| #[trigger] touches(*op, k) ==> k < size,
                forall|k: u64| #[trigger]
                    lookup(self.bank@, k) == if seen(*op, j as int, k) {
                        Stamp { epoch: self.epoch, group, width: accumulator(*op, k) }
                    } else {
                        lookup(old(self).bank@, k)
                    },
            decreases words.count - j,
        {
            let ghost before = self.bank@;
            let k = words.word(op, j);
            if k != 0 {
                assert(touches(*op, k));
                let width = if k % 2 == 0 {
                    words.width
                } else {
                    0
                };
                self.bank.set(k as usize, Stamp { epoch: self.epoch, group, width });
            }
            assert forall|key: u64| #[trigger]
                lookup(self.bank@, key) == if seen(*op, j + 1, key) {
                    Stamp { epoch: self.epoch, group, width: accumulator(*op, key) }
                } else {
                    lookup(old(self).bank@, key)
                } by {
                lemma_seen(*op, j as int, key);
                if key != k || k == 0 {
                    assert(lookup(self.bank@, key) == lookup(before, key));
                }
            }
            j += 1;
        }
    }

    pub fn advance(&mut self, op: &KernelInst) -> (out: Result<Option<Ticket>, RegisterError>)
        ensures
            out is Err ==> *final(self) == *old(self),
            out is Ok ==> {
                let label = out->Ok_0;
                &&& (label is Some <==> issue(*op))
                &&& forall|h: Seq<KernelInst>| #[trigger]
                    old(self).represents(h) ==> {
                        &&& final(self).represents(h.push(*op))
                        &&& register_order(h.push(*op))
                        &&& label is Some ==> label->Some_0.labels(h.push(*op), h.len() as int)
                    }
            },
    {
        let (next, label) = match self.clock.advance(op) {
            Err(e) => return Err(RegisterError::Clock(e)),
            Ok(pair) => pair,
        };
        let issuing = label.is_some();
        if issuing && self.epoch == 0 {
            return Err(RegisterError::MissingFence);
        }
        let words = match Operands::decode(op) {
            Err(e) => return Err(e),
            Ok(words) => words,
        };
        let size = match self.check(op, &words, issuing) {
            Err(e) => return Err(e),
            Ok(n) => n,
        };
        if matches!(op, KernelInst::WgmmaFence) {
            if self.epoch == u64::MAX {
                return Err(RegisterError::FenceOverflow);
            }
            self.epoch += 1;
        }
        let group = match label {
            Some(t) => t.group,
            None => 0,
        };
        self.record(op, &words, size, group);
        self.clock = next;
        proof {
            let pre = old(self);
            assert forall|h: Seq<KernelInst>| #[trigger] pre.represents(h) implies {
                &&& self.represents(h.push(*op))
                &&& register_order(h.push(*op))
                &&& label is Some ==> label->Some_0.labels(h.push(*op), h.len() as int)
            } by {
                let p = h.push(*op);
                lemma_push(h, *op);
                assert(pre.clock.represents(h));
                assert(next.represents(p));
                assert forall|k: u64| #[trigger] touches(*op, k) implies ordered_word(
                    h,
                    *op,
                    k,
                ) by {
                    lookup(pre.bank@, k).lemma_access(h, k, pre.epoch, pre.clock, *op);
                }
                lemma_register_order(h, *op);
                if pre.epoch != 0 {
                    let j = choose|j: int| -1 < j < h.len() && 0 <= j && h[j] is WgmmaFence;
                    assert(p[j] is WgmmaFence);
                    assert(fenced(p, -1));
                } else if self.epoch != 0 {
                    assert(p[h.len() as int] is WgmmaFence);
                    assert(fenced(p, -1));
                }
                assert forall|k: u64| #[trigger] lookup(self.bank@, k).tracks(p, k, self.epoch) by {
                    lookup(pre.bank@, k).lemma_stamp(
                        h,
                        k,
                        pre.epoch,
                        self.epoch,
                        *op,
                        lookup(self.bank@, k),
                    );
                }
            }
        }
        Ok(label)
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::{KernelInst::*, Reg32, Reg64, RegF32};

    fn ss() -> KernelInst {
        WgmmaMmaAsyncSsBf16 {
            d_regs: (0..4).map(|id| RegF32 { id }).collect::<Vec<_>>().into(),
            desc_a: Reg64 { id: 0 },
            desc_b: Reg64 { id: 1 },
            n_dim: 8,
            scale_d: false,
            trans_a: false,
            trans_b: false,
        }
    }

    fn rs() -> KernelInst {
        WgmmaMmaAsyncRsBf16 {
            d_regs: (4..8).map(|id| RegF32 { id }).collect::<Vec<_>>().into(),
            a_r4: [0, 1, 2, 3].map(|id| Reg32 { id }),
            desc_b: Reg64 { id: 1 },
            n_dim: 8,
            scale_d: false,
            trans_b: false,
        }
    }

    fn step(state: &mut Retirement, op: &KernelInst) -> Option<Ticket> {
        let (next, label) = state.advance(op).unwrap();
        *state = next;
        label
    }

    fn commit(state: &mut Retirement) {
        assert_eq!(step(state, &WgmmaCommitGroup), None);
    }

    fn wait(state: &mut Retirement, max_pending: u32) {
        assert_eq!(step(state, &WgmmaWaitGroup { max_pending }), None);
    }

    #[test]
    fn wait_does_not_commit_an_open_batch() {
        let mut s = Retirement::empty();
        assert!(s.drained() && !s.has_open());
        wait(&mut s, 0);
        let a = step(&mut s, &ss()).unwrap();
        wait(&mut s, 0);
        assert!(s.has_open() && !s.complete(a) && !s.drained());
        assert_eq!(step(&mut s, &rs()), Some(a));
        commit(&mut s);
        assert!(!s.has_open() && !s.complete(a) && !s.drained());
        for op in [
            WgmmaFence,
            BarSync,
            BulkCommitGroup,
            BulkWaitGroup {
                max_pending: 0,
                read_only: false,
            },
            FenceProxyAsyncSharedCta,
        ] {
            assert_eq!(s.advance(&op), Ok((s, None)));
        }
        wait(&mut s, 0);
        assert!(s.complete(a) && s.drained());
    }

    #[test]
    fn only_a_covering_wait_releases_each_group() {
        let mut s = Retirement::empty();
        let a = step(&mut s, &ss()).unwrap();
        commit(&mut s);
        let b = step(&mut s, &rs()).unwrap();
        commit(&mut s);
        wait(&mut s, 1);
        assert!(s.complete(a) && !s.complete(b) && !s.drained());
        wait(&mut s, 0);
        assert!(s.complete(a) && s.complete(b) && s.drained());
        wait(&mut s, 7);
        assert!(s.complete(a) && s.complete(b) && s.drained());
    }

    #[test]
    fn wait_drains_older_work_while_the_next_batch_is_open() {
        let mut s = Retirement::empty();
        let a = step(&mut s, &ss()).unwrap();
        commit(&mut s);
        let b = step(&mut s, &rs()).unwrap();
        wait(&mut s, 0);
        assert!(s.complete(a) && !s.complete(b) && s.has_open() && !s.drained());
        commit(&mut s);
        assert!(!s.complete(b) && !s.has_open() && !s.drained());
    }

    #[test]
    fn empty_groups_age_the_suffix_without_adding_work() {
        let mut s = Retirement::empty();
        commit(&mut s);
        assert!(s.drained());
        let a = step(&mut s, &ss()).unwrap();
        commit(&mut s);
        for _ in 0..6 {
            commit(&mut s);
        }
        wait(&mut s, 7);
        assert!(!s.complete(a) && !s.drained());
        commit(&mut s);
        assert!(!s.complete(a));
        assert_eq!(
            s.advance(&WgmmaWaitGroup { max_pending: 8 }),
            Err(Error::InvalidWait)
        );
        wait(&mut s, 7);
        assert!(s.complete(a) && s.drained());
    }

    #[test]
    fn loop_visits_do_not_alias_an_older_slot_generation() {
        let mut s = Retirement::empty();
        let issue_pc = ss();
        let mut slots = [None; 2];
        for visit in 0..12 {
            let slot = &mut slots[visit % 2];
            let current = step(&mut s, &issue_pc).unwrap();
            if let Some(old) = slot.replace(current) {
                assert!(s.complete(old) && !s.complete(current));
            }
            commit(&mut s);
            wait(&mut s, 1);
            assert!(!s.complete(current) && !s.drained());
        }
        wait(&mut s, 0);
        assert!(s.drained());
    }

    fn d(ids: &[u32]) -> KernelInst {
        WgmmaMmaAsyncSsBf16 {
            d_regs: ids
                .iter()
                .map(|&id| RegF32 { id })
                .collect::<Vec<_>>()
                .into(),
            desc_a: Reg64 { id: 0 },
            desc_b: Reg64 { id: 1 },
            n_dim: ids.len() as u32 * 2,
            scale_d: true,
            trans_a: false,
            trans_b: false,
        }
    }

    fn read_f(id: u32) -> KernelInst {
        StGlobalF32 {
            addr_rd: Reg64 { id: 2 },
            val_f: RegF32 { id },
        }
    }

    fn write_f(id: u32) -> KernelInst {
        MovF32 {
            dst_f: RegF32 { id },
            src_f32: F32Operand::Bits { bits: 0 },
        }
    }

    fn read_r(id: u32) -> KernelInst {
        CvtU64U32 {
            dst_rd: Reg64 { id: 9 },
            src_r: Reg32 { id },
        }
    }

    fn write_r(id: u32) -> KernelInst {
        MovU32 {
            dst_r: Reg32 { id },
            src_u32: U32Operand::Imm { val: 0 },
        }
    }

    fn pending(max_pending: u32) -> KernelInst {
        WgmmaWaitGroup { max_pending }
    }

    fn accept(s: &mut RegisterStream, ops: &[KernelInst]) {
        for op in ops {
            s.advance(op).unwrap();
        }
    }

    #[test]
    fn first_issue_and_every_ordinary_touch_need_a_register_fence() {
        let mut s = RegisterStream::empty();
        accept(
            &mut s,
            &[FenceProxyAsyncSharedCta, WgmmaCommitGroup, pending(0)],
        );
        assert_eq!(s.advance(&ss()), Err(RegisterError::MissingFence));
        accept(&mut s, &[WgmmaFence, read_f(3), BarSync, pending(0)]);
        assert_eq!(s.advance(&ss()), Err(RegisterError::MissingFence));
        accept(&mut s, &[WgmmaFence, ss()]);
        for op in [read_f(3), write_f(3)] {
            assert_eq!(s.advance(&op), Err(RegisterError::MissingWait));
        }
        accept(&mut s, &[pending(0), WgmmaFence, WgmmaCommitGroup]);
        assert_eq!(s.advance(&read_f(0)), Err(RegisterError::MissingWait));
        accept(&mut s, &[pending(0), read_f(0), FenceProxyAsyncSharedCta]);
        assert_eq!(s.advance(&ss()), Err(RegisterError::MissingFence));
        accept(&mut s, &[WgmmaFence, write_f(2)]);
        assert_eq!(s.advance(&ss()), Err(RegisterError::MissingFence));
        accept(&mut s, &[WgmmaFence, ss()]);
    }

    #[test]
    fn disjoint_banks_and_descriptor_numbers_do_not_alias() {
        let mut s = RegisterStream::empty();
        accept(
            &mut s,
            &[
                WgmmaFence,
                write_r(0),
                write_r(1),
                ss(),
                read_r(2),
                AddU64Imm {
                    dst_rd: Reg64 { id: 0 },
                    lhs_rd: Reg64 { id: 1 },
                    imm64: 16,
                },
                d(&[4, 5, 6, 7]),
                d(&[0, 1, 2, 3]),
            ],
        );
        assert_eq!(s.advance(&rs()), Err(RegisterError::MissingFence));
        accept(&mut s, &[WgmmaFence, rs()]);
    }

    #[test]
    fn same_shape_chains_only_exempt_overlapping_accumulator_words() {
        let mut s = RegisterStream::empty();
        accept(&mut s, &[WgmmaFence, ss(), WgmmaCommitGroup, write_f(40)]);
        assert_eq!(
            s.advance(&d(&[3, 2, 9, 40])),
            Err(RegisterError::MissingFence)
        );
        // Late failure did not publish earlier positions of the new group.
        accept(
            &mut s,
            &[read_f(9), d(&[3, 2, 12, 41]), WgmmaCommitGroup, pending(1)],
        );
        accept(&mut s, &[read_f(0), write_f(1)]);
        assert_eq!(s.advance(&read_f(3)), Err(RegisterError::MissingWait));
        assert_eq!(s.advance(&write_f(41)), Err(RegisterError::MissingWait));
        accept(&mut s, &[pending(0), d(&[3, 2, 41, 12])]);
    }

    #[test]
    fn changed_shape_requires_both_wait_and_fence_at_shared_words() {
        let mut s = RegisterStream::empty();
        let wide = d(&[9, 8, 7, 6, 5, 4, 11, 3]);
        accept(&mut s, &[WgmmaFence, ss(), WgmmaCommitGroup]);
        assert_eq!(s.advance(&wide), Err(RegisterError::MissingWait));
        accept(&mut s, &[pending(0)]);
        assert_eq!(s.advance(&wide), Err(RegisterError::MissingFence));
        accept(&mut s, &[WgmmaFence, wide, WgmmaFence]);
        assert_eq!(s.advance(&ss()), Err(RegisterError::MissingWait));
        accept(&mut s, &[WgmmaCommitGroup, pending(0), ss()]);
    }

    #[test]
    fn rs_inputs_never_chain_or_retire_on_commit() {
        let mut s = RegisterStream::empty();
        accept(&mut s, &[WgmmaFence, rs(), WgmmaCommitGroup, WgmmaFence]);
        for op in [rs(), read_r(3), write_r(0), read_f(7)] {
            assert_eq!(s.advance(&op), Err(RegisterError::MissingWait));
        }
        accept(&mut s, &[pending(0), rs(), WgmmaCommitGroup, pending(0)]);
        assert_eq!(s.advance(&rs()), Err(RegisterError::MissingFence));
        accept(&mut s, &[WgmmaFence, read_r(1)]);
        assert_eq!(s.advance(&rs()), Err(RegisterError::MissingFence));
        accept(&mut s, &[WgmmaFence, write_r(2)]);
        assert_eq!(s.advance(&rs()), Err(RegisterError::MissingFence));
        accept(&mut s, &[WgmmaFence, rs()]);
    }

    #[test]
    fn register_and_memory_consumers_observe_the_same_empty_group_depth() {
        let mut s = RegisterStream::empty();
        accept(&mut s, &[WgmmaFence]);
        let a = s.advance(&ss()).unwrap().unwrap();
        for _ in 0..7 {
            accept(&mut s, &[WgmmaCommitGroup]);
        }
        accept(&mut s, &[pending(7)]);
        assert!(!s.clock().complete(a));
        assert_eq!(s.advance(&read_f(1)), Err(RegisterError::MissingWait));
        accept(&mut s, &[WgmmaCommitGroup, rs(), pending(7)]);
        assert!(s.clock().complete(a) && s.clock().has_open());
        accept(&mut s, &[read_f(1), pending(0)]);
        assert_eq!(s.advance(&read_r(2)), Err(RegisterError::MissingWait));
        accept(&mut s, &[WgmmaCommitGroup, pending(0), read_r(2)]);
        assert!(s.clock().drained());
    }

    #[test]
    fn reject_hidden_reads_clobbers_and_unsupported_events() {
        let mut s = RegisterStream::empty();
        accept(&mut s, &[WgmmaFence, rs()]);
        let safe = Reg32 { id: 32 };
        let z = RegF32 { id: 64 };
        for op in [
            FmaRnF32 {
                dst_f: z,
                a_f: z,
                b_f: z,
                c_f: RegF32 { id: 7 },
            },
            SelpU32 {
                dst_r: safe,
                a_u32: U32Operand::Imm { val: 0 },
                b_u32: U32Operand::Reg {
                    reg: Reg32 { id: 1 },
                },
                pred: Pred { id: 0 },
            },
            CvtRnBf16x2F32 {
                dst_r: Reg32 { id: 3 },
                hi_f: z,
                lo_f: z,
            },
            LdMatrixX4B16 {
                dst_r4: [safe, safe, safe, Reg32 { id: 2 }],
                addr_r: safe,
                trans: false,
            },
            TmaLoadG2S {
                map_id: 0,
                desc_rd: Reg64 { id: 0 },
                dst_smem: safe,
                coords: vec![safe, safe, Reg32 { id: 0 }].into(),
                mbar: MbarTarget::StaticRegion { region_id: 0 },
            },
        ] {
            assert_eq!(s.advance(&op), Err(RegisterError::MissingWait));
        }
        assert_eq!(
            s.advance(&SetMaxNReg {
                regs: 64,
                is_inc: true
            }),
            Err(RegisterError::Unsupported)
        );
        assert_eq!(
            s.advance(&write_r(u32::MAX)),
            Err(RegisterError::RegisterLimit)
        );
        assert_eq!(s.advance(&d(&[0, 1])), Err(RegisterError::InvalidShape));
        assert_eq!(
            s.advance(&pending(8)),
            Err(RegisterError::Clock(Error::InvalidWait))
        );
        assert!(s.clock().has_open());
    }

    #[test]
    fn last_representable_group_can_still_drain() {
        let mut s = Retirement {
            committed: u64::MAX - 1,
            released: 0,
            latest: 0,
        };
        let a = step(&mut s, &rs()).unwrap();
        commit(&mut s);
        assert_eq!(s.advance(&ss()), Err(Error::CounterOverflow));
        assert_eq!(s.advance(&WgmmaCommitGroup), Err(Error::CounterOverflow));
        assert!(!s.complete(a));
        wait(&mut s, 0);
        assert!(s.complete(a) && s.drained());
    }
}
