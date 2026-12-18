//! Issue and service on one CTA's placed transaction barrier. A ticket is
//! local to this object history. Keep closed entries: a later visit to the
//! same PC by the same issuer must not revive an old ticket. Byte offsets
//! are relative to the full shared box, not just its in-bounds global reads.
use super::*;
use tile::binding::Binding;
use tile::Request;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::set_lib::*;

mod controls;
pub mod history;

verus! {

pub ghost struct Ticket {
    pub issuer: ThreadCoords,
    pub ordinal: nat,
    pub address: int,
    pub generation: nat,
}

pub ghost struct Load {
    pub ticket: Ticket,
    pub pc: nat,
    pub request: Request,
    pub due: Set<int>,
}

pub ghost struct Ledger {
    pub phase: Phase,
    pub loads: Seq<Load>,
}

pub ghost struct Fragment {
    pub ticket: Ticket,
    pub bytes: Set<int>,
}

pub open spec fn issue_load(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    x: Ledger,
) -> Option<(Ledger, ThreadState)> {
    match tile::request(op, inp, l, b, p, lines, ctx, s) {
        Some(q) if valid(x.phase) && q.barrier == Some(x.phase.address) => {
            let ticket = Ticket {
                issuer: ctx.coords,
                ordinal: x.loads.len(),
                address: x.phase.address,
                generation: x.phase.generation,
            };
            let load = Load { ticket, pc: s.pc, request: q, due: set_int_range(0, q.bytes()) };
            Some((Ledger { loads: x.loads.push(load), ..x }, spec_with_pc(s, s.pc + 1)))
        },
        _ => None,
    }
}

/// No order or alignment constraint on fragments. Neither a byte count nor
/// an assertion about previous completions is an input to service.
pub open spec fn enabled(x: Ledger, f: Fragment) -> bool {
    let k = f.ticket;
    let load = x.loads[k.ordinal as int];
    &&& valid(x.phase) && k.ordinal < x.loads.len() && load.ticket == k
    &&& k.address == x.phase.address && k.generation == x.phase.generation
    &&& load.request.barrier == Some(k.address)
    &&& 0 < f.bytes.len() <= 1048575 && f.bytes.subset_of(load.due)
}

pub open spec fn service(x: Ledger, f: Fragment) -> Option<Ledger> {
    if enabled(x, f) {
        let i = f.ticket.ordinal as int;
        let load = x.loads[i];
        let loads = x.loads.update(i, Load { due: load.due.difference(f.bytes), ..load });
        match change(x.phase, Change::Complete(f.bytes.len() as u32)) {
            Some(phase) => Some(Ledger { phase, loads }),
            None => None,
        }
    } else {
        None
    }
}

/// Count every outstanding operation, not just the ticket being served.
pub open spec fn outstanding(loads: Seq<Load>) -> nat
    decreases loads.len(),
{
    if loads.len() == 0 {
        0
    } else {
        outstanding(loads.drop_last()) + loads.last().due.len()
    }
}

pub proof fn lemma_issue_load(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    x: Ledger,
    y: Ledger,
    post: ThreadState,
)
    requires
        issue_load(op, inp, l, b, p, lines, ctx, s, x) == Some((y, post)),
    ensures
        valid(x.phase) && y.phase == x.phase,
        s.pc < lines.len() && lines[s.pc as int] is Inst
            && lines[s.pc as int]->Inst_inst is TmaLoadG2S,
        spec_state_well_formed(s) && spec_state_well_formed(post),
        post == spec_with_pc(s, s.pc + 1) && post.pc == s.pc + 1,
        post.r == s.r && post.rd == s.rd && post.h == s.h && post.f == s.f && post.p == s.p,
        post.mem == s.mem && post.scalar_ordinal == s.scalar_ordinal,
        ({
            let load = y.loads.last();
            let q = load.request;
            &&& y.loads == x.loads.push(load) && load.pc == s.pc
            &&& load.ticket == (Ticket {
                issuer: ctx.coords,
                ordinal: x.loads.len(),
                address: x.phase.address,
                generation: x.phase.generation,
            })
            &&& tile::request(op, inp, l, b, p, lines, ctx, s) == Some(q)
            &&& q.supported() && q.barrier == Some(x.phase.address)
            &&& resolve_target(l, p, s, lines[s.pc as int]->Inst_inst->TmaLoadG2S_mbar) == q.barrier
            &&& load.due == set_int_range(0, q.bytes())
            &&& 0 < q.bytes() == load.due.len() <= 1048575
            &&& outstanding(y.loads) == outstanding(x.loads) + q.bytes()
        }),
{
    hide(tile::request);
    hide(Request::supported);
    hide(resolve_target);
    let q = y.loads.last().request;
    tile::lemma_request(op, inp, l, b, p, lines, ctx, s, q);
    lemma_int_range(0, q.bytes());
    assert(y.loads.drop_last() =~= x.loads);
}

proof fn lemma_update(loads: Seq<Load>, i: int, new: Load)
    requires
        0 <= i < loads.len(),
    ensures
        outstanding(loads.update(i, new)) + loads[i].due.len() == outstanding(loads)
            + new.due.len(),
    decreases loads.len(),
{
    let next = loads.update(i, new);
    if i + 1 == loads.len() {
        assert(next.drop_last() =~= loads.drop_last());
    } else {
        lemma_update(loads.drop_last(), i, new);
        assert(next.drop_last() =~= loads.drop_last().update(i, new));
        assert(next.last() == loads.last());
    }
}

proof fn lemma_empty(loads: Seq<Load>, i: int)
    requires
        0 <= i < loads.len(),
        outstanding(loads) == 0,
    ensures
        loads[i].due == Set::<int>::empty(),
    decreases loads.len(),
{
    if i + 1 < loads.len() {
        lemma_empty(loads.drop_last(), i);
    } else {
        loads[i].due.lemma_len0_is_empty();
    }
}

/// The global proof supplies the whole rest of this generation. `other`
/// covers outstanding bytes tracked outside this ledger, never permission
/// to service them here. Arrivals include those with zero expected bytes.
pub ghost struct Outside {
    pub arrivals: nat,
    pub expect: nat,
    pub unissued: nat,
    pub other: nat,
}

pub open spec fn remaining(loads: Seq<Load>, r: Outside) -> balance::Remaining {
    balance::Remaining {
        arrivals: r.arrivals,
        expect: r.expect,
        credit: outstanding(loads) + r.unissued + r.other,
    }
}

pub open spec fn accounted(x: Ledger, r: Outside) -> bool {
    balance::pending(x.phase, remaining(x.loads, r))
}

/// Issue moves the actual box from unissued to outstanding, not into debt.
pub proof fn lemma_reserve(x: Ledger, y: Ledger, r: Outside, t: Outside)
    requires
        accounted(x, r),
        y.phase == x.phase && y.loads.len() > 0,
        outstanding(y.loads) == outstanding(x.loads) + y.loads.last().request.bytes(),
        r.unissued == t.unissued + y.loads.last().request.bytes(),
        r == (Outside { unissued: r.unissued, ..t }),
    ensures
        accounted(y, t),
        remaining(x.loads, r) == remaining(y.loads, t),
{
}

pub open spec fn preserved(before: Phase, y: Ledger, t: Outside) -> bool {
    &&& valid(y.phase) && y.phase.address == before.address && y.phase.expected == before.expected
    &&& if balance::empty(remaining(y.loads, t)) {
        &&& y.phase.generation == before.generation + 1 && !y.phase.observed
        &&& y.phase.pending == before.expected && y.phase.debt == 0
        &&& t.arrivals == 0 && t.expect == 0 && t.unissued == 0 && t.other == 0
        &&& forall|i: int|
            0 <= i < y.loads.len() ==> (#[trigger] y.loads[i]).due == Set::<int>::empty()
    } else {
        &&& y.phase.generation == before.generation && accounted(y, t)
    }
}

proof fn lemma_counter(x: Ledger, r: Outside, d: Change, loads: Seq<Load>, t: Outside) -> (phase:
    Phase)
    requires
        accounted(x, r),
        balance::consumes(remaining(x.loads, r), d, remaining(loads, t)),
    ensures
        change(x.phase, d) == Some(phase),
        preserved(x.phase, Ledger { phase, loads }, t),
{
    let out = balance::lemma_prefix(x.phase, remaining(x.loads, r), d, remaining(loads, t));
    if balance::empty(remaining(loads, t)) {
        assert forall|i: int| 0 <= i < loads.len() implies (#[trigger] loads[i]).due == Set::<
            int,
        >::empty() by {
            lemma_empty(loads, i);
        }
    }
    out
}

/// For *any* eligible service, derive the counter step, including negative
/// debt before expectation. All other tickets and outside work are framed.
pub proof fn lemma_service(x: Ledger, r: Outside, f: Fragment) -> (y: Ledger)
    requires
        accounted(x, r),
        enabled(x, f),
    ensures
        service(x, f) == Some(y),
        change(x.phase, Change::Complete(f.bytes.len() as u32)) == Some(y.phase),
        preserved(x.phase, y, r),
        outstanding(y.loads) + f.bytes.len() == outstanding(x.loads),
        ({
            let i = f.ticket.ordinal as int;
            let old = x.loads[i];
            &&& y.loads == x.loads.update(i, Load { due: old.due.difference(f.bytes), ..old })
            &&& y.loads[i].due.len() + f.bytes.len() == old.due.len()
        }),
        forall|g: Fragment|
            g.ticket == f.ticket && !f.bytes.disjoint(g.bytes) ==> !#[trigger] enabled(y, g),
{
    let i = f.ticket.ordinal as int;
    let old = x.loads[i];
    let new = Load { due: old.due.difference(f.bytes), ..old };
    let loads = x.loads.update(i, new);
    assert(new.due.disjoint(f.bytes));
    assert(new.due.union(f.bytes) =~= old.due);
    lemma_set_disjoint_lens(new.due, f.bytes);
    lemma_update(x.loads, i, new);
    let d = Change::Complete(f.bytes.len() as u32);
    let phase = lemma_counter(x, r, d, loads, r);
    let y = Ledger { phase, loads };
    assert forall|g: Fragment| g.ticket == f.ticket && !f.bytes.disjoint(g.bytes) implies !(
    #[trigger] enabled(y, g)) by {
        if enabled(y, g) {
            assert(g.bytes.subset_of(new.due));
            assert(f.bytes.disjoint(g.bytes));
        }
    }
    y
}

/// Only the fetched arrival supplies `n`. The caller must account for the
/// remaining participants and expectations, not assume that issue succeeds.
pub proof fn lemma_arrival(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    s: ThreadState,
    x: Ledger,
    r: Outside,
    n: u32,
    t: Outside,
) -> (a: issue::Issued)
    requires
        accounted(x, r),
        spec_state_well_formed(s) && s.pc < lines.len() && lines[s.pc as int] is Inst,
        arrival(l, p, s, lines[s.pc as int]->Inst_inst, x.phase.address) == Some(Change::Arrive(n)),
        r == (Outside { arrivals: t.arrivals + 1, expect: t.expect + n as nat, ..t }),
        t.arrivals == 0 ==> t.expect == 0,
    ensures
        issue::issue(l, p, lines, s, Some(x.phase)) == Some(a),
        a.post == spec_with_pc(s, s.pc + 1) && a.delta == Some(Change::Arrive(n)),
        change(x.phase, Change::Arrive(n)) == Some(a.phase),
        preserved(x.phase, Ledger { phase: a.phase, ..x }, t),
{
    hide(arrival);
    let d = Change::Arrive(n);
    let phase = lemma_counter(x, r, d, x.loads, t);
    issue::Issued { phase, post: spec_with_pc(s, s.pc + 1), delta: Some(d) }
}

} // verus!
