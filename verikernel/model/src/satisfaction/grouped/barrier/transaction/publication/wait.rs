//! One synchronized warp at a lowered parity loop. The enclosing execution
//! supplies the live cut and the matching generation history for these lanes.
//! The three physical rounds sample the object at the try, not at the label.
//! Neither an observation nor a unanimous exit establishes data visibility,
//! scheduling justice, or permission to reuse the storage.
use super::*;
use crate::warp::warp_ready;
use phase::credit::{
    self,
    history::{
        generation::{
            complete, funded, reached,
            reuse::{self, Visit},
            Projection,
        },
        Step,
    },
    Ledger,
};

mod controls;

verus! {

pub ghost struct Cut {
    pub cta: Cta,
    pub live: Live,
    pub warp: int,
    pub history: Seq<Step>,
    pub index: int,
}

impl Cut {
    /// No register, context, operand or per-lane history supplied by a witness.
    pub open spec fn visit(self, a: int) -> Visit {
        let pre = self.live.xs[self.warp].group.warp.threads[a];
        let inst = self.cta.lines[pre.pc as int + 1]->Inst_inst;
        Visit {
            history: self.history,
            ctx: self.cta.contexts[32 * self.warp + a],
            pre,
            target: inst->MbarrierWaitParity_target,
            parity: inst->MbarrierWaitParity_parity,
            pred: inst->MbarrierWaitParity_pred,
        }
    }

    pub open spec fn ready(self, d: Projection) -> bool {
        let b = self.cta;
        let z = self.live;
        let g = self.warp;
        let u = z.xs[g].group.warp;
        let c = b.contexts[0];
        &&& b.lines == d.lines && eligible(b, z.xs, g) && dispatch::coherent(z)
        &&& grid_geometry(&d.launch) && b.warps * 32 == d.launch.block[0]
        &&& c.target_arch == d.launch.target_arch
        &&& c.coords.cta_x < grid_ctas(&d.launch) == c.coords.ncta_x
        &&& c.coords.cta_y == 0 && c.coords.cta_z == 0
        &&& c.coords.ncta_y == 1 && c.coords.ncta_z == 1
        &&& rounds::full(u) && warp_ready(b.lines, u.threads)
        &&& forall|a: int| 0 <= a < 32 ==> (#[trigger] self.visit(a)).waiting(d)
        &&& funded(d, self.history) && 0 <= self.index <= self.history.len()
        &&& reached(d, self.history.take(self.index)) is Some
    }

    pub open spec fn test(self, d: Projection, a: int, report: bool) -> Option<
        (phase::Phase, ThreadState),
    > {
        let v = self.visit(a);
        let x = reached(d, self.history.take(self.index))->Some_0;
        phase::poll(&d.launch, d.placement, d.lines, v.ctx, v.pre, x.phase, report)
    }
}

pub ghost enum Outcome {
    Retry,
    Release,
    Divergent,
}

pub ghost struct After {
    pub live: Live,
    pub ledger: Ledger,
    pub outcome: Outcome,
}

/// A positive observation by even one lane sets the object flag. Only a
/// unanimous positive report takes the whole warp past the branch.
pub open spec fn attempt(d: Projection, w: Cut, reports: Seq<bool>) -> Option<After> {
    if w.ready(d) && reports.len() == 32 && (forall|a: int|
        0 <= a < 32 ==> #[trigger] w.test(d, a, reports[a]) is Some) {
        let x = reached(d, w.history.take(w.index))->Some_0;
        let z = w.live;
        let t = z.xs[w.warp];
        let threads = Seq::new(32, |a: int| w.test(d, a, reports[a])->Some_0.1);
        let warp = rounds::WarpState { threads, ..t.group.warp };
        let group = Group { warp, round: t.group.round + 3, ..t.group };
        let live = Live { xs: z.xs.update(w.warp, Local { group, ..t }), ..z };
        let phase = phase::Phase {
            observed: x.phase.observed || reports.contains(true),
            ..x.phase
        };
        let outcome = if !reports.contains(true) {
            Outcome::Retry
        } else if !reports.contains(false) {
            Outcome::Release
        } else {
            Outcome::Divergent
        };
        Some(After { live, ledger: Ledger { phase, ..x }, outcome })
    } else {
        None
    }
}

/// The control edges and the intervening non-scalar instruction, at their
/// actual PCs. Negative tests overwrite the predicate too.
pub open spec fn executed(d: Projection, w: Cut, a: int, report: bool, post: ThreadState) -> bool {
    let v = w.visit(a);
    let c = v.ctx;
    let s = v.pre;
    let t = spec_with_pc(s, s.pc + 1);
    let u = spec_with_pc(spec_set_p(s, v.pred.id, report), s.pc + 2);
    let x = reached(d, w.history.take(w.index))->Some_0;
    &&& c.coords.tid_x == 32 * w.warp + a && c.coords.lane_id == a
    &&& c.coords.cta_x == w.cta.contexts[0].coords.cta_x
    &&& c.coords == thread_coords(
        &d.launch,
        c.coords.cta_x as nat * d.launch.block[0] as nat + c.coords.tid_x as nat,
    )
    &&& v.waiting(d) && phase::waiting_for(
        x.phase,
        d.initial.generation,
        resolve_parity(s, v.parity)->Some_0,
    )
    &&& w.test(d, a, report) == Some(
        (phase::Phase { observed: x.phase.observed || report, ..x.phase }, post),
    )
    &&& spec_step(d.lines, c, s) == StepOutcome::Next(t)
    &&& try_wait(&d.launch, d.placement, d.lines, t, report) == Some(
        Attempt { address: d.initial.address, parity: (d.initial.generation % 2) as int, post: u },
    )
    &&& spec_step(d.lines, c, u) == StepOutcome::Next(post)
    &&& post == spec_with_pc(
        spec_set_p(s, v.pred.id, report),
        if report {
            s.pc + 3
        } else {
            s.pc
        },
    )
    &&& spec_current_p(post, v.pred) == Ok(report) && spec_state_well_formed(post)
    &&& report ==> reuse::linked(d, v, reuse::at(d, 1).initial)
}

pub proof fn lemma_lane(d: Projection, w: Cut, a: int, report: bool)
    requires
        w.ready(d),
        0 <= a < 32,
    ensures
        placement::admissible(&d.launch, d.placement),
        w.test(d, a, report) is Some <==> !report || w.index == w.history.len() && complete(
            d,
            w.history,
        ),
        w.test(d, a, report) matches Some((_, post)) ==> executed(d, w, a, report, post),
{
    hide(dispatch::coherent);
    hide(phase::poll);
    hide(try_wait);
    hide(spec_step);
    hide(wait_layout);
    hide(resolve_target);
    hide(resolve_parity);
    hide(spec_state_well_formed);
    hide(placement::admissible);
    hide(funded);
    hide(reached);
    let b = w.cta;
    let g = w.warp;
    let v = w.visit(a);
    let c = v.ctx;
    frame::lemma_participant(b, g, a);
    let m = grouped::members(b.contexts, g);
    assert(rounds::participants(m) && m[a] == c);
    crate::geometry::lemma_grid_index(&d.launch, c.coords.cta_x as nat, c.coords.tid_x as nat);
    assert(v.waiting(d));
    lemma_resolved(&d.launch, d.placement, v.pre, v.target, d.initial.address);
    let x = reuse::lemma_wait(d, v, w.index);
    lemma_retry(&d.launch, d.placement, d.lines, c, v.pre, report, v.target, v.parity, v.pred);
    if w.test(d, a, report) is Some {
        reveal(phase::poll);
        assert(retry(&d.launch, d.placement, d.lines, c, v.pre, report) is Some);
    }
}

pub open spec fn framed(w: Cut, y: Live) -> bool {
    let z = w.live;
    let g = w.warp;
    let t = z.xs[g];
    let u = y.xs[g];
    &&& dispatch::coherent(y) && eligible(w.cta, y.xs, g)
    &&& y.views == z.views && y.seen == z.seen && y.xs.len() == z.xs.len()
    &&& forall|h: int| 0 <= h < z.xs.len() && h != g ==> #[trigger] y.xs[h] == z.xs[h]
    &&& u.visits == t.visits && u.group.round == t.group.round + 3
    &&& rounds::full(u.group.warp) && u.group.warp.ideals == t.group.warp.ideals
    &&& u.group.warp.traces == t.group.warp.traces
}

proof fn lemma_frame(d: Projection, w: Cut, reports: Seq<bool>, r: After)
    requires
        attempt(d, w, reports) == Some(r),
    ensures
        framed(w, r.live),
{
    hide(grouped::publication::separated);
    hide(Visit::waiting);
    hide(Cut::test);
    hide(fixed);
    hide(funded);
    hide(reached);
    let b = w.cta;
    let g = w.warp;
    let z = w.live;
    let y = r.live;
    assert forall|j: Issue| #[trigger] y.seen.dom().contains(j) implies 0 <= j.0 < y.xs.len() && j.1
        < y.xs[j.0].group.round by {
        assert(j.1 < z.xs[j.0].group.round);
    }
    assert forall|k: int| 0 <= k < y.xs[g].visits.len() implies #[trigger] released(
        b,
        y.xs,
        k,
        y.xs[g].visits[k],
    ) by {
        assert(released(b, z.xs, k, z.xs[g].visits[k]));
        assert forall|h: int| 0 <= h < y.xs.len() implies {
            let visits = (#[trigger] y.xs[h]).visits;
            &&& k < visits.len() && visits[k] == z.xs[g].visits[k]
        } by {
            assert(y.xs[h].visits == z.xs[h].visits);
        }
    }
}

/// Exact domain, not a premise that the requested successor exists. A
/// short final history still permits all negative reports and no positive.
pub proof fn lemma_attempt(d: Projection, w: Cut, reports: Seq<bool>)
    requires
        w.ready(d),
        reports.len() == 32,
    ensures
        attempt(d, w, reports) is Some <==> !reports.contains(true) || w.index == w.history.len()
            && complete(d, w.history),
        attempt(d, w, reports) matches Some(r) ==> {
            let x = reached(d, w.history.take(w.index))->Some_0;
            let ts = r.live.xs[w.warp].group.warp.threads;
            let pc = w.live.xs[w.warp].group.warp.threads[0].pc;
            &&& framed(w, r.live) && r.ledger.loads == x.loads
            &&& forall|a: int| 0 <= a < 32 ==> executed(d, w, a, reports[a], #[trigger] ts[a])
            &&& reports.contains(true) ==> r.ledger.phase == reuse::at(d, 1).initial
                && credit::outstanding(x.loads) == 0
            &&& r.outcome is Retry <==> !reports.contains(true)
            &&& r.outcome is Release <==> !reports.contains(false)
            &&& match r.outcome {
                Outcome::Retry => r.ledger == x && (Cut { live: r.live, ..w }).ready(d) && forall|
                    a: int,
                |
                    0 <= a < 32 ==> (#[trigger] ts[a]).pc == pc,
                Outcome::Release => forall|a: int| 0 <= a < 32 ==> (#[trigger] ts[a]).pc == pc + 3,
                Outcome::Divergent => !warp_ready(d.lines, ts) && exists|a: int, b: int|
                    0 <= a < 32 && 0 <= b < 32 && (#[trigger] ts[a]).pc == pc && (
                    #[trigger] ts[b]).pc == pc + 3,
            }
        },
{
    hide(Cut::test);
    hide(dispatch::coherent);
    hide(fixed);
    hide(reached);
    hide(funded);
    hide(complete);
    hide(wait_layout);
    hide(resolve_target);
    hide(phase::poll);
    hide(try_wait);
    hide(spec_step);
    hide(credit::outstanding);
    hide(credit::history::paid);
    hide(credit::history::source);
    let paid = w.index == w.history.len() && complete(d, w.history);
    if paid || !reports.contains(true) {
        assert forall|a: int| 0 <= a < 32 implies #[trigger] w.test(d, a, reports[a]) is Some by {
            lemma_lane(d, w, a, reports[a]);
        }
    } else {
        let a = choose|a: int| 0 <= a < reports.len() && #[trigger] reports[a];
        lemma_lane(d, w, a, reports[a]);
        assert(attempt(d, w, reports) is None);
        return;
    }
    let r = attempt(d, w, reports)->Some_0;
    lemma_frame(d, w, reports, r);
    let ts = r.live.xs[w.warp].group.warp.threads;
    let pre = w.live.xs[w.warp].group.warp.threads;
    assert forall|a: int| 0 <= a < 32 implies executed(d, w, a, reports[a], #[trigger] ts[a]) by {
        lemma_lane(d, w, a, reports[a]);
    }
    if reports.contains(true) {
        let a = choose|a: int| 0 <= a < reports.len() && #[trigger] reports[a];
        assert(executed(d, w, a, reports[a], ts[a]));
        assert(w.history.take(w.index) =~= w.history);
        if reports.contains(false) {
            let b = choose|b: int| 0 <= b < reports.len() && !(#[trigger] reports[b]);
            assert(ts[b].pc == pre[0].pc && ts[a].pc == pre[0].pc + 3);
        }
    } else {
        let next = Cut { live: r.live, ..w };
        assert forall|a: int| 0 <= a < 32 implies (#[trigger] next.visit(a)).waiting(d) by {
            assert(ts[a] == spec_set_p(pre[a], w.visit(a).pred.id, false));
            assert(w.visit(a).waiting(d));
            reveal(resolve_target);
        }
        assert(warp_ready(d.lines, ts));
    }
}

} // verus!
