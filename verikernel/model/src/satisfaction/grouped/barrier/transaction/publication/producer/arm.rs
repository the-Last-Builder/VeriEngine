//! Predicated fallthrough into an elected arm with no else body. Every
//! inactive lane has taken the same forward branch to the first matching
//! label. The label is serviced once, after the issuer reaches it too.
use super::*;
use crate::satisfaction::grouped::realization;
use crate::warp::rounds::words;

pub mod fresh;

verus! {

pub ghost struct Arm {
    pub header: nat,
    pub join: nat,
}

pub open spec fn elected(line: FlatPtxLine) -> bool {
    line matches FlatPtxLine::Inst { inst } && (inst is MbarrierInit || inst is TmaLoadG2S
        || inst is MbarrierArrive || inst is MbarrierArriveExpectTx)
}

impl Arm {
    /// Only instructions whose successful issue preserves the guard can
    /// be crossed. In particular, no intervening label or retry edge.
    pub open spec fn valid(self, lines: Seq<FlatPtxLine>) -> bool {
        &&& self.header + 1 < self.join < lines.len()
        &&& lines[self.header as int] matches FlatPtxLine::BranchIf {
            negated: true,
            target_label,
            ..
        } && spec_find_label(lines, target_label) == Some(self.join) && lines[self.join as int] == (
        FlatPtxLine::Label { id: target_label })
        &&& forall|i: int| self.header < i < self.join ==> #[trigger] elected(lines[i])
    }

    pub open spec fn pc(self, lane: int, a: int, pc: nat) -> nat {
        if a != lane && self.header < pc < self.join {
            self.join
        } else {
            pc
        }
    }

    /// Dynamic guard values are read from the register named by the
    /// actual branch. Uniform PCs alone do not establish an election.
    pub open spec fn at(
        self,
        lines: Seq<FlatPtxLine>,
        u: rounds::WarpState,
        lane: int,
        pc: nat,
    ) -> bool {
        let p = lines[self.header as int]->BranchIf_pred;
        &&& self.valid(lines) && self.header <= pc <= self.join + 1
        &&& rounds::full(u) && 0 <= lane < 32
        &&& forall|a: int|
            0 <= a < 32 ==> {
                let r = #[trigger] u.threads[a];
                &&& spec_state_well_formed(r) && r.pc == self.pc(lane, a, pc)
                &&& spec_current_p(r, p) == Ok(a == lane)
            }
    }

    pub open spec fn holds(self, lines: Seq<FlatPtxLine>, u: rounds::WarpState, lane: int) -> bool {
        let pc = u.threads[lane].pc;
        self.header < pc < self.join && self.at(lines, u, lane, pc)
    }

    /// Pure frame used to state both endpoints. An instruction still
    /// requires its own issue result and object history, not just a lift.
    pub open spec fn next(self, z: Live, g: int, lane: int) -> Live {
        let ts = z.xs[g].group.warp.threads;
        let pc = ts[lane].pc + 1;
        advance(z, g, Seq::new(32, |a: int| spec_with_pc(ts[a], self.pc(lane, a, pc))))
    }
}

/// There is no scheduling choice or caller-supplied mask in a lift.
pub open spec fn waiting(lines: Seq<FlatPtxLine>, u: rounds::WarpState, lane: int) -> bool {
    exists|d: Arm| #[trigger] d.holds(lines, u, lane)
}

pub proof fn lemma_waiting(lines: Seq<FlatPtxLine>, u: rounds::WarpState, lane: int, a: int) -> (d:
    Arm)
    requires
        waiting(lines, u, lane),
        0 <= a < 32,
        a != lane,
    ensures
        d.holds(lines, u, lane),
        ({
            let s = u.threads[lane];
            let r = u.threads[a];
            let p = lines[d.header as int]->BranchIf_pred;
            &&& s.pc < r.pc == d.join < lines.len() && lines[r.pc as int] is Label
            &&& spec_current_p(s, p) == Ok(true) && spec_current_p(r, p) == Ok(false)
            &&& forall|i: int| s.pc <= i < r.pc ==> #[trigger] elected(lines[i])
        }),
{
    let d = choose|d: Arm| d.holds(lines, u, lane);
    assert(d.at(lines, u, lane, u.threads[lane].pc));
    d
}

/// Branch and join are real ordinary rounds. Packed register views must
/// survive them even if they contain live overrides.
proof fn control(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    d: Arm,
    lane: int,
    pc: nat,
)
    requires
        eligible(b, z.xs, g),
        dispatch::coherent(z),
        z.views[g].len() == 32,
        d.at(b.lines, z.xs[g].group.warp, lane, pc),
        pc == d.header || pc == d.join,
    ensures
        dispatch::apply(l, p, b, q, z, g) == Some(d.next(z, g, lane)),
{
    hide(spec_exec_inst);
    hide(crate::ideal::ideal_transfer);
    hide(grouped::attempt);
    hide(realization::response);
    hide(packet::service);
    let x = z.xs[g];
    let u = x.group.warp;
    let y = d.next(z, g, lane);
    let v = y.xs[g].group.warp;
    let cs = grouped::members(b.contexts, g);
    assert(u.threads[lane].pc == pc);
    assert(rounds::participants(cs));
    assert forall|a: int| 0 <= a < 32 implies {
        let s = #[trigger] u.threads[a];
        &&& s.pc == pc
        &&& spec_step(b.lines, cs[a], s) == StepOutcome::Next(v.threads[a])
        &&& crate::ideal::ideal_step(b.lines, cs[a], s, u.ideals[a]) == Some(v.ideals[a])
        &&& spec_step_mem_event(b.lines, cs[a], s, x.group.round) is None
    } by {
        assert(v.threads[a] == spec_with_pc(u.threads[a], d.pc(lane, a, pc + 1)));
    }
    assert(rounds::ordinary(b.lines, cs, x.group.round, u, v));
    lemma_work(b, g, x, v);
    assert(step(b, g, x) == y.xs[g]);
    assert(words::advance(b.lines, u, z.views[g]) =~= z.views[g]);
    assert(z.views.update(g, z.views[g]) =~= z.views);
    assert(realization::service(l, p, b, q, z, g) == Some(y));
    dispatch::lemma_ordinary(l, p, b, q, z, g, y);
}

/// The active PC advances and the distance to the common successor
/// strictly decreases, including for arbitrarily long straight-line arms.
/// This is a physical frame, not an assumption that each issue succeeds.
pub proof fn lemma_step(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    d: Arm,
    lane: int,
    pc: nat,
)
    requires
        eligible(b, z.xs, g),
        dispatch::coherent(z),
        attached(l, b),
        z.views[g].len() == 32,
        d.at(b.lines, z.xs[g].group.warp, lane, pc),
        pc <= d.join,
    ensures
        ({
            let y = d.next(z, g, lane);
            let x = z.xs[g];
            let t = y.xs[g];
            let u = x.group.warp;
            let v = t.group.warp;
            &&& eligible(b, y.xs, g) && dispatch::coherent(y)
            &&& d.at(b.lines, v, lane, pc + 1) && v.threads[lane].pc == pc + 1
            &&& t.group.round == x.group.round + 1 && t.visits == x.visits
            &&& y.views == z.views && y.seen == z.seen
            &&& v.ideals == u.ideals && v.traces == u.traces
            &&& forall|h: int| 0 <= h < b.warps && h != g ==> #[trigger] y.xs[h] == z.xs[h]
            &&& if pc == d.header || pc == d.join {
                dispatch::apply(l, p, b, q, z, g) == Some(y)
            } else {
                &&& peers(b, z, g, lane) && waiting(b.lines, u, lane)
                &&& lift(l, b, z, g, lane) == Some(y)
                &&& forall|a: int|
                    0 <= a < 32 && a != lane ==> #[trigger] v.threads[a] == u.threads[a]
            }
        }),
{
    hide(spec_exec_inst);
    hide(dispatch::apply);
    let u = z.xs[g].group.warp;
    let y = d.next(z, g, lane);
    let v = y.xs[g].group.warp;
    assert(u.threads[lane].pc == pc);
    assert(y == advance(z, g, v.threads));
    lemma_clock(b, z, g, v.threads);
    assert forall|a: int| 0 <= a < 32 implies {
        let r = #[trigger] v.threads[a];
        &&& spec_state_well_formed(r) && r.pc == d.pc(lane, a, pc + 1)
        &&& spec_current_p(r, b.lines[d.header as int]->BranchIf_pred) == Ok(a == lane)
    } by {
        assert(spec_state_well_formed(u.threads[a]));
    }
    if pc == d.header || pc == d.join {
        control(l, p, b, q, z, g, d, lane, pc);
    } else {
        assert(d.holds(b.lines, u, lane));
        assert(waiting(b.lines, u, lane));
        assert(peers(b, z, g, lane));
        let t = lift(l, b, z, g, lane)->Some_0;
        assert(t.xs[g].group.warp.threads =~= v.threads);
    }
}

} // verus!
