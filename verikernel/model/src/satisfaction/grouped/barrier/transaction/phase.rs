//! One placed transaction barrier. Its counters change on arrival and on
//! completion, not when the copy is issued. Credits can precede expectations.
//! A parity test reads one bit; only a separately tracked consumer position
//! can justify which phase it observed.
use super::*;

pub mod balance;
pub mod credit;
pub mod issue;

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

pub proof fn lemma_change(b: Phase, d: Change, t: Phase)
    requires
        change(b, d) == Some(t),
    ensures
        valid(b),
        valid(t),
        b.address == t.address,
        b.expected == t.expected,
        b.generation <= t.generation <= b.generation + 1,
        b.generation < t.generation ==> t.pending == t.expected && t.debt == 0 && !t.observed,
        d is Complete ==> b.pending == 0 || b.generation == t.generation && t.pending == b.pending,
{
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

pub proof fn lemma_initial(
    l: &CoreLaunch,
    p: Placement,
    s: ThreadState,
    m: MbarTarget,
    n: u32,
    b: Phase,
)
    requires
        init(l, p, s, KernelInst::MbarrierInit { target: m, expected_arrivals: n }) == Some(b),
    ensures
        valid(b),
        b == start(b.address, n as nat),
        resolve_target(l, p, s, m) == Some(b.address),
{
}

/// The consumer must still be waiting for the active or immediately
/// preceding phase. This is a proof obligation, not an operand of `poll`.
pub open spec fn waiting_for(b: Phase, ordinal: nat, bit: int) -> bool {
    ordinal <= b.generation <= ordinal + 1 && bit == ordinal % 2
}

pub proof fn lemma_poll(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    b: Phase,
    ordinal: nat,
    reported: bool,
    target: MbarTarget,
    parity: ParityOperand,
    pred: Pred,
)
    requires
        valid(b),
        wait_layout(lines, s.pc),
        lines[s.pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity { target, parity, pred },
        }),
        ctx.target_arch == l.target_arch,
        spec_state_well_formed(s),
        pred.id < s.p.len(),
        resolve_target(l, p, s, target) == Some(b.address),
        resolve_parity(s, parity) is Some,
        waiting_for(b, ordinal, resolve_parity(s, parity)->Some_0),
    ensures
        ({
            let t = poll(l, p, lines, ctx, s, b, reported);
            &&& t is Some <==> !reported || b.generation == ordinal + 1
            &&& if let Some((next, u)) = t {
                &&& next == (Phase { observed: b.observed || reported, ..b })
                &&& reported ==> next.observed && next.generation == ordinal + 1
                &&& u == spec_with_pc(
                    spec_set_p(s, pred.id, reported),
                    if reported {
                        s.pc + 3
                    } else {
                        s.pc
                    },
                )
            } else {
                reported && b.generation == ordinal
            }
        }),
{
    hide(spec_step);
    lemma_retry(l, p, lines, ctx, s, reported, target, parity, pred);
    let bit = resolve_parity(s, parity)->Some_0;
    assert(parity_passes(b, bit) <==> b.generation == ordinal + 1);
}

/// Two phases per slot restore the same parity. A lagging consumer can see
/// a successful raw test even though the corresponding payload is stale.
proof fn wrapped_wait_is_not_current(b: Phase, n: nat)
    requires
        b.generation == n + 3,
    ensures
        parity_passes(b, (n % 2) as int),
        !waiting_for(b, n, (n % 2) as int),
        waiting_for(b, n + 2, (n % 2) as int),
{
}

proof fn cannot_arrive_before_observation(b: Phase, d: Change, t: Phase, bytes: u32)
    requires
        change(b, d) == Some(t),
        t.generation == b.generation + 1,
    ensures
        change(t, Change::Arrive(bytes)) is None,
{
}

} // verus!
