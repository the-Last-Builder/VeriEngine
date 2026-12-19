//! Full-CTA `bar.sync 0` in one fixed x block. Arrival commits the PC;
//! release gates the next service, including a terminal fetch. This supplies
//! order, not shared bytes, asynchronous completion or a visibility policy.
use crate::dispatch::*;
use crate::ir::*;
use crate::launch::*;
use crate::operational::*;
use crate::satisfaction::grid::joint::{self, *};
use crate::satisfaction::grouped::*;
use crate::satisfaction::*;
use crate::warp::rounds::{self, WarpState};
use crate::warp::shuffle;
use vstd::prelude::*;

verus! {

pub ghost struct Cta {
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
    pub init: ThreadState,
    pub warps: nat,
    /// A local response for the fetched work instruction, not evidence of
    /// its physical legality. The consumer must justify the returned warp.
    pub work: spec_fn(int, Local) -> Option<WarpState>,
}

/// The expected width is fixed before any service, not inferred from the
/// warps that happen to show up. Choices remain private to each lane.
pub open spec fn fixed(b: Cta) -> bool {
    &&& 1 <= b.warps <= 32
    &&& b.contexts.len() == b.warps * 32
    &&& forall|g: int|
        0 <= g < b.warps ==> {
            let c = #[trigger] members(b.contexts, g);
            let a = b.contexts[0];
            &&& rounds::participants(c)
            &&& c[0].coords.tid_x == g * 32
            &&& c[0].coords.cta_x == a.coords.cta_x && c[0].coords.cta_y == a.coords.cta_y
            &&& c[0].coords.cta_z == a.coords.cta_z
            &&& c[0].coords.ncta_x == a.coords.ncta_x && c[0].coords.ncta_y == a.coords.ncta_y
            &&& c[0].coords.ncta_z == a.coords.ncta_z
            &&& c[0].target_arch == a.target_arch
            &&& c[0].params_u32 == a.params_u32 && c[0].params_u64 == a.params_u64
        }
}

/// One log per physical ordinal. The index is the generation, the entry is
/// the lowered PC. Keeping older entries lets slow and fast warps overlap.
pub ghost struct Local {
    pub group: Group,
    pub visits: Seq<nat>,
}

pub open spec fn start(init: ThreadState) -> Local {
    Local {
        group: Group { round: 0, warp: rounds::start(init), status: Status::Ready },
        visits: Seq::empty(),
    }
}

pub open spec fn at_barrier(lines: Seq<FlatPtxLine>, c: Seq<ThreadContext>, w: WarpState) -> bool {
    &&& rounds::participants(c) && rounds::full(w)
    &&& crate::warp::warp_ready(lines, w.threads)
    &&& lines[w.threads[0].pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
}

/// Only the selected physical warp's uniform, well-formed fetch can
/// request a response. This says nothing about operands or memory views.
pub open spec fn at_work(b: Cta, g: int, x: Local) -> bool {
    let w = x.group.warp;
    &&& fixed(b) && 0 <= g < b.warps && x.group.status is Ready
    &&& rounds::full(w) && crate::warp::warp_ready(b.lines, w.threads)
    &&& match b.lines[w.threads[0].pc as int] {
        FlatPtxLine::Inst { inst } => crate::satisfaction::work_instruction(inst)
            || inst is FenceProxyAsyncSharedCta || warpgroup::collective(inst),
        _ => false,
    }
}

/// Unpaced local dispatch. Only `run` may select a warp for CTA service.
pub open spec fn step(b: Cta, g: int, x: Local) -> Local {
    let lines = b.lines;
    let c = members(b.contexts, g);
    let w = x.group.warp;
    if at_barrier(lines, c, w) {
        let threads = Seq::new(32, |l: int| spec_with_pc(w.threads[l], w.threads[l].pc + 1));
        Local {
            group: Group { round: x.group.round + 1, warp: WarpState { threads, ..w }, ..x.group },
            visits: x.visits.push(w.threads[0].pc),
        }
    } else if at_work(b, g, x) {
        let group = match (b.work)(g, x) {
            Some(warp) => Group { round: x.group.round + 1, warp, ..x.group },
            None => Group { status: Status::Fault, ..x.group },
        };
        Local { group, ..x }
    } else {
        Local { group: attempt(lines, c, x.group), ..x }
    }
}

/// A rendezvous on reached locals; `lemma_release_order` recovers the
/// underlying service and instruction for each matching visit.
pub open spec fn released(b: Cta, xs: Seq<Local>, k: int, pc: nat) -> bool {
    &&& fixed(b) && xs.len() == b.warps
    &&& 0 <= k
    &&& forall|h: int|
        0 <= h < xs.len() ==> {
            let v = (#[trigger] xs[h]).visits;
            &&& k < v.len() && v[k] == pc
        }
}

/// No path, predicted success, service budget or fairness in enabledness.
/// A malformed fetch may fault, but a waiting warp cannot even attempt it.
pub open spec fn eligible(b: Cta, xs: Seq<Local>, g: int) -> bool {
    &&& fixed(b) && xs.len() == b.warps
    &&& 0 <= g < xs.len() && xs[g].group.status is Ready
    &&& forall|k: int|
        0 <= k < xs[g].visits.len() ==> #[trigger] released(b, xs, k, xs[g].visits[k])
}

pub open spec fn run(b: Cta, s: Seq<int>) -> Seq<Local>
    decreases s.len(),
{
    if s.len() == 0 {
        Seq::new(b.warps, |_: int| start(b.init))
    } else {
        let xs = run(b, s.drop_last());
        let g = s.last();
        if eligible(b, xs, g) {
            xs.update(g, step(b, g, xs[g]))
        } else {
            xs
        }
    }
}

pub open spec fn admissible(b: Cta, s: Seq<int>) -> bool
    decreases s.len(),
{
    if s.len() == 0 {
        fixed(b)
    } else {
        admissible(b, s.drop_last()) && eligible(b, run(b, s.drop_last()), s.last())
    }
}

} // verus!
/// Reference traces execute each warp in isolation, ignoring waits only.
/// No reference schedule, global completion or per-warp fairness premise.
pub mod service {
    use super::*;

    use vstd::prelude::*;

    verus! {

/// One ready state per fetch, including the final Ret. Every intervening
/// transition is local dispatch on the preceding reached state. In
/// particular the same response function sees the same reached local as
/// in `run`. Physical validity of these responses is a separate obligation.
pub open spec fn executable(b: Cta, g: int, path: Seq<Local>) -> bool {
    let c = members(b.contexts, g);
    &&& path.len() > 0 && path[0] == start(b.init)
    &&& forall|i: int|
        0 <= i < path.len() ==> {
            let x = #[trigger] path[i];
            x.group.status is Ready && x.group.round == i
        }
    &&& forall|i: int|
        0 <= i && i + 1 < path.len() ==> #[trigger] step(b, g, path[i]) == path[i + 1]
    &&& terminal(b.lines, c, path.last().group.warp)
}

/// Equal *ordered* PC sequences, including repeated visits. Work between
/// them, total round counts and choice streams need not agree.
pub open spec fn balanced(b: Cta, paths: Seq<Seq<Local>>) -> bool {
    &&& fixed(b) && paths.len() == b.warps
    &&& forall|g: int|
        0 <= g < b.warps ==> {
            let path = #[trigger] paths[g];
            &&& executable(b, g, path)
            &&& path.last().visits == paths[0].last().visits
        }
}

pub open spec fn lengths(paths: Seq<Seq<Local>>) -> Seq<nat> {
    Seq::new(paths.len(), |g: int| paths[g].last().group.round)
}

pub open spec fn groups(xs: Seq<Local>) -> Seq<Group> {
    Seq::new(xs.len(), |g: int| xs[g].group)
}

pub open spec fn tracks(path: Seq<Local>, x: Local) -> bool {
    let i = x.group.round as int;
    &&& i < path.len() && !(x.group.status is Fault)
    &&& x.visits == path[i].visits && x.group.warp == path[i].group.warp
    &&& x.group.status is Retired ==> i == path.len() - 1
}

/// Unbounded stuttering is permitted between services. The only liveness
/// premise is eventual *aggregate* service if an enabled warp exists.
pub open spec fn serviced(b: Cta, history: spec_fn(nat) -> Seq<int>) -> bool {
    &&& forall|i: nat| admissible(b, #[trigger] history(i))
    &&& forall|i: nat, j: nat|
        i < j ==> {
            &&& (#[trigger] history(i)).len() <= (#[trigger] history(j)).len()
            &&& history(j).take(history(i).len() as int) == history(i)
        }
    &&& forall|i: nat, g: int| #[trigger]
        eligible(b, run(b, history(i)), g) ==> exists|j: nat|
            j > i && (#[trigger] history(j)).len() > history(i).len()
}

} // verus!
}

/// One CTA's physical `mbarrier` operands and one lowered parity-wait attempt.
/// Addresses name storage, not dynamic generations. `ready` is the result of
/// this try only; the service must justify it for the returned address and bit.
pub mod transaction {
    use crate::ir::*;
    use crate::launch::placement::{self, Placement};
    use crate::launch::*;
    use crate::machine::*;
    use crate::operational::*;
    use crate::warp::matrix::SharedRange;
    use vstd::prelude::*;

    verus! {

/// The entire `.b64` object must lie in one bound static byte array. In
/// particular neither alignment padding nor the launch budget supplies bytes.
pub open spec fn covers(l: &CoreLaunch, p: Placement, id: u32, a: int) -> bool {
    match placement::binding(l, p, id) {
        Some(r) => r.base <= a && a + 8 <= r.base + r.bytes,
        None => false,
    }
}

/// Absolute CTA byte address. A symbol names the base, whereas a register
/// can also name an aligned interior object in the same placement.
pub open spec fn resolve_target(
    l: &CoreLaunch,
    p: Placement,
    s: ThreadState,
    target: MbarTarget,
) -> Option<int> {
    match target {
        MbarTarget::StaticRegion { region_id } => match placement::binding(l, p, region_id) {
            Some(r) if r.bytes >= 8 => Some(r.base as int),
            _ => None,
        },
        MbarTarget::AddrReg { addr } => match spec_current_r(s, addr) {
            Ok(a) if a % 8 == 0 && (exists|id: u32| covers(l, p, id, a)) => Some(a),
            _ => None,
        },
    }
}

/// Do not truncate a register or immediate to its low bit.
pub open spec fn resolve_parity(s: ThreadState, parity: ParityOperand) -> Option<int> {
    let value = match parity {
        ParityOperand::Imm { val } => Ok(val as int),
        ParityOperand::Reg { reg } => spec_current_r(s, reg),
    };
    match value {
        Ok(bit) if bit == 0 || bit == 1 => Some(bit),
        _ => None,
    }
}

pub ghost struct Attempt {
    pub address: int,
    pub parity: int,
    pub post: ThreadState,
}

/// Fetch just the try instruction. This is the only non-scalar transition
/// in the retry sequence. A rejected attempt supplies no successor.
pub open spec fn try_wait(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    s: ThreadState,
    ready: bool,
) -> Option<Attempt> {
    if s.pc >= lines.len() || !spec_state_well_formed(s) {
        None
    } else {
        match lines[s.pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } } => {
                match (
                    resolve_target(l, p, s, target),
                    resolve_parity(s, parity),
                    spec_commit_p(s, pred, Ok(ready)),
                ) {
                    (Some(address), Some(bit), Ok(t)) => Some(
                        Attempt { address, parity: bit, post: spec_with_pc(t, s.pc + 1) },
                    ),
                    _ => None,
                }
            },
            _ => None,
        }
    }
}

/// Check the actual retry PC as well as the printed label ID. In particular
/// a duplicate earlier label cannot redirect a failed try elsewhere.
pub open spec fn wait_layout(lines: Seq<FlatPtxLine>, pc: nat) -> bool {
    &&& pc + 2 < lines.len()
    &&& match (lines[pc as int], lines[pc as int + 1]) {
        (
            FlatPtxLine::Label { id },
            FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { pred, .. } },
        ) => {
            &&& lines[pc as int + 2] == (FlatPtxLine::BranchIf {
                pred,
                negated: true,
                target_label: id,
            })
            &&& spec_find_label(lines, id) == Some(pc)
        },
        _ => false,
    }
}

/// Compose two ordinary steps around exactly one try, starting at the label.
/// This is not an atomicity requirement on service of those three lines.
pub open spec fn retry(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    ready: bool,
) -> Option<Attempt> {
    if ctx.target_arch != l.target_arch || !wait_layout(lines, s.pc) {
        None
    } else {
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(t) => match try_wait(l, p, lines, t, ready) {
                Some(x) => match spec_step(lines, ctx, x.post) {
                    StepOutcome::Next(post) => Some(Attempt { post, ..x }),
                    _ => None,
                },
                None => None,
            },
            _ => None,
        }
    }
}

} // verus!
    /// One placed transaction barrier. Its counters change on arrival and on
/// completion, not when the copy is issued. Credits can precede expectations.
/// A parity test reads one bit; only a separately tracked consumer position
/// can justify which phase it observed.
pub mod phase {
        use super::*;

        use vstd::prelude::*;

        verus! {

pub ghost struct Phase {
    pub address: int,
    pub generation: nat,
    pub expected: nat,
    pub pending: nat,
    pub debt: int,
    // At least one successful test of the preceding phase before a new arrival.
    pub observed: bool,
}

pub open spec fn in_range(n: int) -> bool {
    -1048575 <= n <= 1048575
}

pub open spec fn valid(b: Phase) -> bool {
    &&& 0 < b.expected <= 1048575
    &&& b.pending <= b.expected
    &&& in_range(b.debt)
    &&& b.pending > 0 || b.debt != 0
}

pub open spec fn start(address: int, expected: nat) -> Phase {
    Phase { address, generation: 0, expected, pending: expected, debt: 0, observed: true }
}

pub open spec fn init(l: &CoreLaunch, p: Placement, s: ThreadState, inst: KernelInst) -> Option<
    Phase,
> {
    match inst {
        KernelInst::MbarrierInit { target, expected_arrivals } if 0 < expected_arrivals
            <= 1048575 => match resolve_target(l, p, s, target) {
            Some(a) => Some(start(a, expected_arrivals as nat)),
            None => None,
        },
        _ => None,
    }
}

/// These are the two counter changes, not two ways of arriving. Completing
/// a byte transfer never decrements the number of outstanding arrivals.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Change {
    Arrive(u32),
    Complete(u32),
}

pub open spec fn arrival(
    l: &CoreLaunch,
    p: Placement,
    s: ThreadState,
    inst: KernelInst,
    a: int,
) -> Option<Change> {
    match inst {
        KernelInst::MbarrierArrive { target } if resolve_target(l, p, s, target) == Some(a) => Some(
            Change::Arrive(0),
        ),
        KernelInst::MbarrierArriveExpectTx { target, tx_bytes } if resolve_target(l, p, s, target)
            == Some(a) && tx_bytes <= 1048575 => Some(Change::Arrive(tx_bytes)),
        _ => None,
    }
}

pub open spec fn change(b: Phase, delta: Change) -> Option<Phase> {
    let (arrivals, bytes) = match delta {
        Change::Arrive(n) => (1nat, n as int),
        Change::Complete(n) => (0nat, -(n as int)),
    };
    let pending = b.pending - arrivals;
    let debt = b.debt + bytes;
    if !valid(b) || !in_range(bytes) || !in_range(debt) || (arrivals > 0 && !b.observed) || pending
        < 0 || (arrivals == 0 && bytes == 0) {
        None
    } else if pending == 0 && debt == 0 {
        Some(
            Phase {
                generation: b.generation + 1,
                pending: b.expected,
                debt: 0,
                observed: false,
                ..b
            },
        )
    } else {
        Some(Phase { pending: pending as nat, debt, ..b })
    }
}

pub open spec fn parity_passes(b: Phase, bit: int) -> bool {
    bit == 0 && b.generation % 2 == 1 || bit == 1 && b.generation % 2 == 0
}

/// A failed test may retry; this transition grants neither fairness nor
/// progress. A positive observation must be justified at the reached object.
pub open spec fn poll(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    b: Phase,
    reported: bool,
) -> Option<(Phase, ThreadState)> {
    match retry(l, p, lines, ctx, s, reported) {
        Some(x) if valid(b) && x.address == b.address && (!reported || parity_passes(
            b,
            x.parity,
        )) => Some((Phase { observed: b.observed || reported, ..b }, x.post)),
        _ => None,
    }
}

/// The consumer must still be waiting for the active or immediately
/// preceding phase. This is a proof obligation, not an operand of `poll`.
pub open spec fn waiting_for(b: Phase, ordinal: nat, bit: int) -> bool {
    ordinal <= b.generation <= ordinal + 1 && bit == ordinal % 2
}

} // verus!
        /// An inductive obligation for every prefix, not an order selected to make
/// the barrier finish. A transfer may discharge its bytes in positive pieces.
/// Attribution of each piece to a real outstanding copy is a service premise.
pub mod balance {
            use super::*;

            use vstd::prelude::*;

            verus! {

/// Arrivals still to execute, bytes still to expect, and bytes still to
/// complete. Even a zero-byte arrival is a separate required participant.
pub ghost struct Remaining {
    pub arrivals: nat,
    pub expect: nat,
    pub credit: nat,
}

pub open spec fn possible(r: Remaining) -> bool {
    &&& r.arrivals <= 1048575 && r.expect <= 1048575 && r.credit <= 1048575
    &&& r.arrivals == 0 ==> r.expect == 0
}

pub open spec fn empty(r: Remaining) -> bool {
    r.arrivals == 0 && r.expect == 0 && r.credit == 0
}

pub open spec fn pending(b: Phase, r: Remaining) -> bool {
    &&& valid(b) && b.observed && possible(r)
    &&& b.pending == r.arrivals
    &&& b.debt == r.credit - r.expect
}

/// Choose any outstanding arrival, or any nonempty part of a credit.
/// No ordering premise between expectation and completion is necessary.
pub open spec fn consumes(r: Remaining, d: Change, t: Remaining) -> bool {
    &&& possible(t)
    &&& match d {
        Change::Arrive(n) => r.arrivals == t.arrivals + 1 && r.expect == t.expect + n && r.credit
            == t.credit,
        Change::Complete(n) => r.arrivals == t.arrivals && r.expect == t.expect && n > 0 && r.credit
            == t.credit + n,
    }
}

/// A closed phase consumes all arrivals and credits from a fresh generation.
/// This relation permits an arbitrary phase number, not just the first use.
pub open spec fn balanced(b: Phase, r: Remaining) -> bool {
    &&& valid(b) && b.observed && b.pending == b.expected && b.debt == 0
    &&& possible(r) && r.arrivals == b.expected && r.credit == r.expect
}

pub open spec fn schedule(r: Remaining, steps: Seq<Change>) -> bool
    decreases steps.len(),
{
    if steps.len() == 0 {
        empty(r)
    } else {
        exists|t: Remaining| #[trigger] consumes(r, steps[0], t) && schedule(t, steps.drop_first())
    }
}

pub open spec fn execute(b: Phase, steps: Seq<Change>) -> Option<Phase>
    decreases steps.len(),
{
    if steps.len() == 0 {
        Some(b)
    } else {
        match change(b, steps[0]) {
            Some(next) => execute(next, steps.drop_first()),
            None => None,
        }
    }
}

} // verus!
        }

        /// One reached producer instruction on a placed barrier. `None` is storage
        /// with no live object, not permission to reinitialize an existing phase.
        /// Copy completion and a consumer's successful wait are separate steps.
        pub mod issue {
            use super::*;

            use vstd::prelude::*;

            verus! {

pub ghost struct Issued {
    pub phase: Phase,
    pub post: ThreadState,
    pub delta: Option<Change>,
}

pub open spec fn issue(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    s: ThreadState,
    prior: Option<Phase>,
) -> Option<Issued> {
    if s.pc >= lines.len() || !spec_state_well_formed(s) {
        None
    } else if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
        let post = spec_with_pc(s, s.pc + 1);
        match prior {
            None => match init(l, p, s, inst) {
                Some(phase) => Some(Issued { phase, post, delta: None }),
                None => None,
            },
            Some(b) => match arrival(l, p, s, inst, b.address) {
                Some(d) => match change(b, d) {
                    Some(phase) => Some(Issued { phase, post, delta: Some(d) }),
                    None => None,
                },
                None => None,
            },
        }
    } else {
        None
    }
}

} // verus!
        }
    }
}

/// Lockstep issue is one selection of four consecutive, aligned warps. Reduce
/// it to the existing CTA transitions; no partial bundle is a service boundary.
/// Eligibility reads reached locals only. Operand, response and completion
/// legality are separate from this scheduler.
pub mod warpgroup {
    use super::service::*;
    use super::*;

    use vstd::prelude::*;

    verus! {

pub open spec fn collective(inst: KernelInst) -> bool {
    crate::warp::retirement::issue(inst) || inst is WgmmaFence || inst is WgmmaCommitGroup
        || inst is WgmmaWaitGroup
}

pub open spec fn together(b: Cta, g: int, x: Local) -> bool {
    &&& at_work(b, g, x)
    &&& collective(b.lines[x.group.warp.threads[0].pc as int]->Inst_inst)
}

pub type Site = (nat, nat);

pub open spec fn site(x: Local) -> Site {
    (x.visits.len(), x.group.warp.threads[0].pc)
}

pub open spec fn leader(g: int) -> int {
    g - g % 4
}

pub open spec fn ready(b: Cta, xs: Seq<Local>, g: int) -> bool {
    &&& eligible(b, xs, g)
    &&& if together(b, g, xs[g]) {
        &&& leader(g) == g && g + 4 <= xs.len()
        &&& forall|h: int|
            g <= h < g + 4 ==> {
                let x = #[trigger] xs[h];
                &&& eligible(b, xs, h) && together(b, h, x) && site(x) == site(xs[g])
            }
    } else {
        true
    }
}

pub open spec fn width(b: Cta, xs: Seq<Local>, g: int) -> nat {
    if together(b, g, xs[g]) {
        4
    } else {
        1
    }
}

/// Linearization of an atomic dispatch, not additional scheduler choices.
pub open spec fn append(s: Seq<int>, g: int, n: nat) -> Seq<int>
    decreases n,
{
    if n == 0 {
        s
    } else {
        append(s, g, (n - 1) as nat).push(g + n - 1)
    }
}

pub open spec fn expand(b: Cta, picks: Seq<int>) -> Seq<int>
    decreases picks.len(),
{
    if picks.len() == 0 {
        Seq::empty()
    } else {
        let s = expand(b, picks.drop_last());
        append(s, picks.last(), width(b, run(b, s), picks.last()))
    }
}

pub open spec fn scheduled(b: Cta, picks: Seq<int>) -> bool
    decreases picks.len(),
{
    if picks.len() == 0 {
        fixed(b)
    } else {
        let prior = picks.drop_last();
        scheduled(b, prior) && ready(b, run(b, expand(b, prior)), picks.last())
    }
}

} // verus!
    /// Match ordered collective occurrences, not program counters. Equal suffixes
/// include duplicates and the number of preceding full-CTA releases. Only the
/// four participating warps need to agree, not unrelated work between sites.
pub mod agenda {
        use super::*;

        use vstd::prelude::*;

        verus! {

pub type Paths = Seq<Seq<Local>>;

pub open spec fn remaining(b: Cta, g: int, path: Seq<Local>, i: int) -> Seq<Site>
    decreases path.len() - i,
{
    if i < 0 || i + 1 >= path.len() {
        Seq::empty()
    } else {
        let tail = remaining(b, g, path, i + 1);
        if together(b, g, path[i]) {
            seq![site(path[i])] + tail
        } else {
            tail
        }
    }
}

pub open spec fn pending(b: Cta, paths: Paths, xs: Seq<Local>, g: int) -> Seq<Site> {
    remaining(b, g, paths[g], xs[g].group.round as int)
}

pub open spec fn aligned(b: Cta, paths: Paths, xs: Seq<Local>) -> bool {
    forall|g: int|
        0 <= g < xs.len() && (#[trigger] pending(b, paths, xs, g)).len() > 0 ==> {
            let a = leader(g);
            &&& a + 4 <= xs.len()
            &&& forall|h: int|
                a <= h < a + 4 ==> #[trigger] pending(b, paths, xs, h) == pending(b, paths, xs, g)
        }
}

pub open spec fn paired(b: Cta, paths: Paths) -> bool {
    balanced(b, paths) && aligned(b, paths, run(b, Seq::empty()))
}

} // verus!
    }

    /// Service bounds count physical warp fetches. Each collective pick pays for
    /// four, each other pick for one. Stuttering needs no per-warp fairness.
    pub mod progress {
        use super::agenda::*;
        use super::*;

        use vstd::prelude::*;

        verus! {

/// An unbounded number of idle ticks is allowed between two dispatches,
/// but an enabled machine must eventually receive *some* next pick.
pub open spec fn served(b: Cta, history: spec_fn(nat) -> Seq<int>) -> bool {
    &&& forall|i: nat| scheduled(b, #[trigger] history(i))
    &&& forall|i: nat, j: nat|
        i < j ==> {
            &&& (#[trigger] history(i)).len() <= (#[trigger] history(j)).len()
            &&& history(j).take(history(i).len() as int) == history(i)
        }
    &&& forall|i: nat, g: int| #[trigger]
        ready(b, run(b, expand(b, history(i))), g) ==> exists|j: nat|
            j > i && (#[trigger] history(j)).len() > history(i).len()
}

} // verus!
    }

    /// Simultaneously ready picks share a CTA generation but no physical warp.
    /// Readiness depends on the selected locals and already released visits only.
    pub mod selection {
        use super::*;

        use vstd::prelude::*;

        verus! {

pub open spec fn visits_extend(xs: Seq<Local>, ys: Seq<Local>) -> bool {
    &&& ys.len() == xs.len()
    &&& forall|i: int|
        0 <= i < xs.len() ==> {
            let a = xs[i].visits;
            let v = (#[trigger] ys[i]).visits;
            &&& a.len() <= v.len()
            &&& forall|k: int| 0 <= k < a.len() ==> #[trigger] v[k] == a[k]
        }
}

} // verus!
    }
}
