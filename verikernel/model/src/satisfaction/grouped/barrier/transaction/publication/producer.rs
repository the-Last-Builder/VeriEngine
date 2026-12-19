//! One elected instruction at a live CTA cut. The enclosing run supplies
//! that cut and its complete object history. Feed both outputs (the new
//! Live and extended history) to the next round; no new lane snapshots.
//! This does not grant publication, byte service, or scheduler progress.
use super::*;
use phase::credit::{
    self,
    history::{
        generation::{self, Projection},
        Step,
    },
    Ledger, Ticket,
};
use vstd::set_lib::*;

pub mod arm;

verus! {

/// Every peer has a real control successor. At a structured join only,
/// that edge waits for the issuer. Ret, faults and instructions still fail.
pub open spec fn peers(b: Cta, z: Live, g: int, lane: int) -> bool {
    let u = z.xs[g].group.warp;
    forall|a: int|
        0 <= a < 32 && a != lane ==> {
            let s = #[trigger] u.threads[a];
            &&& spec_state_well_formed(s) && s.pc < b.lines.len() && !(b.lines[s.pc as int] is Inst)
            &&& spec_step(b.lines, b.contexts[32 * g + a], s) is Next
        }
}

/// Physical part only. The elected PC increment must be justified by
/// `issue` or `issue_load`; this is not itself an instruction semantics.
pub open spec fn lift(l: &CoreLaunch, b: Cta, z: Live, g: int, lane: int) -> Option<Live> {
    let x = z.xs[g];
    let u = x.group.warp;
    if eligible(b, z.xs, g) && dispatch::coherent(z) && attached(l, b) && 0 <= lane < 32
        && rounds::full(u) && peers(b, z, g, lane) {
        let threads = Seq::new(
            32,
            |a: int|
                {
                    let s = u.threads[a];
                    if a == lane {
                        spec_with_pc(s, s.pc + 1)
                    } else if arm::waiting(b.lines, u, lane) {
                        s
                    } else {
                        spec_step(b.lines, b.contexts[32 * g + a], s)->Next_0
                    }
                },
        );
        Some(advance(z, g, threads))
    } else {
        None
    }
}

pub open spec fn attached(l: &CoreLaunch, b: Cta) -> bool {
    let c = b.contexts[0];
    &&& grid_geometry(l) && b.warps * 32 == l.block[0] && c.target_arch == l.target_arch
    &&& c.coords.cta_x < grid_ctas(l) == c.coords.ncta_x
    &&& c.coords.cta_y == 0 && c.coords.cta_z == 0
    &&& c.coords.ncta_y == 1 && c.coords.ncta_z == 1
}

pub open spec fn advance(z: Live, g: int, threads: Seq<ThreadState>) -> Live {
    let x = z.xs[g];
    let warp = rounds::WarpState { threads, ..x.group.warp };
    let group = Group { warp, round: x.group.round + 1, ..x.group };
    Live { xs: z.xs.update(g, Local { group, ..x }), ..z }
}

proof fn lemma_clock(b: Cta, z: Live, g: int, threads: Seq<ThreadState>)
    requires
        eligible(b, z.xs, g),
        dispatch::coherent(z),
    ensures
        eligible(b, advance(z, g, threads).xs, g),
        dispatch::coherent(advance(z, g, threads)),
{
    hide(grouped::publication::separated);
    let x = z.xs[g];
    let y = advance(z, g, threads);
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
        assert(released(b, z.xs, k, x.visits[k]));
        assert forall|h: int| 0 <= h < y.xs.len() implies {
            let visits = (#[trigger] y.xs[h]).visits;
            &&& k < visits.len() && visits[k] == x.visits[k]
        } by {
            assert(y.xs[h].visits == z.xs[h].visits);
        }
    }
}

/// Inspect any physical lane of the selected warp, including the issuer.
pub proof fn lemma_frame(l: &CoreLaunch, b: Cta, z: Live, g: int, lane: int, y: Live, a: int)
    requires
        lift(l, b, z, g, lane) == Some(y),
        0 <= a < 32,
    ensures
        grid_geometry(l) && b.warps * 32 == l.block[0],
        eligible(b, z.xs, g) && eligible(b, y.xs, g) && 0 <= lane < 32,
        dispatch::coherent(z) && dispatch::coherent(y),
        y.seen == z.seen && y.views == z.views && y.xs.len() == z.xs.len(),
        forall|h: int| 0 <= h < b.warps && h != g ==> #[trigger] y.xs[h] == z.xs[h],
        ({
            let x = z.xs[g];
            let u = x.group.warp;
            let t = y.xs[g];
            let v = t.group.warp;
            let s = u.threads[lane];
            &&& t.visits == x.visits && t.group.round == x.group.round + 1
            &&& rounds::full(u) && rounds::full(v) && v.ideals == u.ideals && v.traces == u.traces
            &&& v.threads[lane] == spec_with_pc(s, s.pc + 1)
            &&& {
                let c = b.contexts[32 * g + a];
                let r = u.threads[a];
                let post = v.threads[a];
                &&& c.target_arch == l.target_arch && c.coords.tid_x == 32 * g + a
                &&& c.coords.lane_id == a && c.coords.cta_x == b.contexts[0].coords.cta_x
                &&& c.coords == thread_coords(
                    l,
                    c.coords.cta_x as nat * l.block[0] as nat + c.coords.tid_x as nat,
                )
                &&& a != lane ==> {
                    &&& spec_state_well_formed(r) && r.pc < b.lines.len() && !(
                    b.lines[r.pc as int] is Inst)
                    &&& spec_step(b.lines, c, r) is Next
                    &&& if arm::waiting(b.lines, u, lane) {
                        &&& b.lines[r.pc as int] is Label && s.pc < r.pc
                        &&& post == r && spec_step(b.lines, c, r) == StepOutcome::Next(
                            spec_with_pc(r, r.pc + 1),
                        )
                    } else {
                        spec_step(b.lines, c, r) == StepOutcome::Next(post)
                    }
                    &&& post == spec_with_pc(r, post.pc) && spec_state_well_formed(post)
                    &&& crate::ideal::ideal_step(b.lines, c, r, u.ideals[a]) == Some(v.ideals[a])
                    &&& spec_step_mem_event(b.lines, c, r, x.group.round) is None
                }
            }
        }),
{
    hide(spec_exec_inst);
    hide(crate::ideal::ideal_transfer);
    hide(grouped::publication::separated);
    let x = z.xs[g];
    let u = x.group.warp;
    let v = y.xs[g].group.warp;
    assert(y == advance(z, g, v.threads));
    lemma_clock(b, z, g, v.threads);
    let c = b.contexts[32 * g + a];
    let m = grouped::members(b.contexts, g);
    frame::lemma_participant(b, g, a);
    assert(rounds::participants(m) && m[a] == c);
    crate::geometry::lemma_grid_index(l, c.coords.cta_x as nat, c.coords.tid_x as nat);
    let s = u.threads[lane];
    assert(v.threads[lane] == spec_with_pc(s, s.pc + 1));
    if a != lane {
        let r = u.threads[a];
        let post = v.threads[a];
        assert(spec_step(b.lines, c, r) is Next);
        if arm::waiting(b.lines, u, lane) {
            arm::lemma_waiting(b.lines, u, lane, a);
        } else {
            assert(spec_step(b.lines, c, r) == StepOutcome::Next(post));
        }
        assert(post == spec_with_pc(r, post.pc));
    }
}

pub ghost struct Round {
    pub live: Live,
    pub step: Step,
    pub ledger: Ledger,
}

/// Fetch only from the selected pre-thread. The history fixes the ledger;
/// there is no separate current phase, ticket, or byte count to choose.
pub open spec fn produce(d: Projection, b: Cta, z: Live, g: int, lane: int, h: Seq<Step>) -> Option<
    Round,
> {
    let l = &d.launch;
    let p = d.placement;
    if b.lines != d.lines {
        None
    } else if let (Some(live), Some(x)) = (lift(l, b, z, g, lane), generation::reached(d, h)) {
        let c = b.contexts[32 * g + lane];
        let s = z.xs[g].group.warp.threads[lane];
        if let Some((ledger, t)) = credit::issue_load(
            &d.op,
            &d.inp,
            l,
            d.binding,
            p,
            b.lines,
            c,
            s,
            x,
        ) {
            Some(Round { live, step: Step::Load(c, s, t), ledger })
        } else if let Some(a) = issue::issue(l, p, b.lines, s, Some(x.phase)) {
            Some(
                Round {
                    live,
                    step: Step::Arrive(s, a.post),
                    ledger: Ledger { phase: a.phase, ..x },
                },
            )
        } else {
            None
        }
    } else {
        None
    }
}

pub proof fn lemma_produce(
    d: Projection,
    b: Cta,
    z: Live,
    g: int,
    lane: int,
    h: Seq<Step>,
    r: Round,
) -> (x: Ledger)
    requires
        produce(d, b, z, g, lane, h) == Some(r),
    ensures
        d.lines == b.lines && placement::admissible(&d.launch, d.placement),
        lift(&d.launch, b, z, g, lane) == Some(r.live),
        eligible(b, z.xs, g) && 0 <= lane < 32 && dispatch::coherent(z),
        eligible(b, r.live.xs, g) && dispatch::coherent(r.live),
        r.live.xs[g].group.round == z.xs[g].group.round + 1,
        generation::reached(d, h) == Some(x) && generation::reached(d, h.push(r.step)) == Some(
            r.ledger,
        ),
        phase::valid(x.phase) && phase::valid(r.ledger.phase),
        ({
            let l = &d.launch;
            let p = d.placement;
            let c = b.contexts[32 * g + lane];
            let s = z.xs[g].group.warp.threads[lane];
            let t = r.live.xs[g].group.warp.threads[lane];
            let y = r.ledger;
            let inst = b.lines[s.pc as int]->Inst_inst;
            &&& c.coords.tid_x == 32 * g + lane && c.coords.lane_id == lane
            &&& s.pc < b.lines.len() && b.lines[s.pc as int] is Inst
            &&& spec_state_well_formed(s) && spec_state_well_formed(t)
            &&& t == spec_with_pc(s, s.pc + 1)
            &&& match r.step {
                Step::Load(_, _, _) => {
                    let load = y.loads.last();
                    let q = load.request;
                    &&& r.step == Step::Load(c, s, t) && inst is TmaLoadG2S
                    &&& credit::issue_load(&d.op, &d.inp, l, d.binding, p, b.lines, c, s, x)
                        == Some((y, t))
                    &&& y.phase == x.phase && y.loads == x.loads.push(load) && load.pc == s.pc
                    &&& load.ticket == (Ticket {
                        issuer: c.coords,
                        ordinal: x.loads.len(),
                        address: x.phase.address,
                        generation: x.phase.generation,
                    })
                    &&& tile::request(&d.op, &d.inp, l, d.binding, p, b.lines, c, s) == Some(q)
                    &&& q.barrier == Some(x.phase.address) && resolve_target(
                        l,
                        p,
                        s,
                        inst->TmaLoadG2S_mbar,
                    ) == q.barrier
                    &&& load.due == set_int_range(0, q.bytes()) && 0 < q.bytes() == load.due.len()
                    &&& credit::outstanding(y.loads) == credit::outstanding(x.loads) + q.bytes()
                },
                Step::Arrive(_, _) => {
                    let delta = phase::arrival(l, p, s, inst, x.phase.address);
                    &&& r.step == Step::Arrive(s, t) && y.loads == x.loads
                    &&& issue::issue(l, p, b.lines, s, Some(x.phase)) == Some(
                        Issued { phase: y.phase, post: t, delta },
                    )
                    &&& delta is Some && phase::change(x.phase, delta->Some_0) == Some(y.phase)
                    &&& match inst {
                        KernelInst::MbarrierArrive { target } => resolve_target(l, p, s, target)
                            == Some(x.phase.address) && delta == Some(phase::Change::Arrive(0)),
                        KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => resolve_target(
                            l,
                            p,
                            s,
                            target,
                        ) == Some(x.phase.address) && delta == Some(
                            phase::Change::Arrive(tx_bytes),
                        ),
                        _ => false,
                    }
                },
                Step::Complete(_) => false,
            }
        }),
{
    hide(peers);
    hide(spec_step);
    hide(eligible);
    hide(dispatch::coherent);
    hide(tile::request);
    hide(credit::issue_load);
    hide(credit::service);
    hide(phase::change);
    hide(placement::admissible);
    hide(resolve_target);
    let l = &d.launch;
    let p = d.placement;
    let c = b.contexts[32 * g + lane];
    let s = z.xs[g].group.warp.threads[lane];
    let x = generation::reached(d, h)->Some_0;
    lemma_frame(l, b, z, g, lane, r.live, lane);
    assert(h.push(r.step).drop_last() =~= h);
    if let Some((y, t)) = credit::issue_load(&d.op, &d.inp, l, d.binding, p, b.lines, c, s, x) {
        credit::lemma_issue_load(&d.op, &d.inp, l, d.binding, p, b.lines, c, s, x, y, t);
        tile::lemma_request(&d.op, &d.inp, l, d.binding, p, b.lines, c, s, y.loads.last().request);
    } else {
        let a = issue::issue(l, p, b.lines, s, Some(x.phase))->Some_0;
        issue::lemma_issue(l, p, b.lines, s, Some(x.phase), a);
    }
    x
}

/// The first published request is an actual issue if its peers can step.
/// In particular, mere eligibility of a lane at a uniform load is not enough.
pub proof fn lemma_first(
    d: Projection,
    w: Publication,
    prefix: Seq<int>,
    z: Live,
    g: int,
    lane: int,
    q: tile::Request,
) -> (r: Round)
    requires
        d.lines == w.cta.lines && d.initial == w.init.phase,
        request(&d.op, &d.inp, &d.launch, d.binding, d.placement, w, prefix, z, g, lane) == Some(q),
        peers(w.cta, z, g, lane),
    ensures
        produce(d, w.cta, z, g, lane, Seq::empty()) == Some(r),
        generation::reached(d, seq![r.step]) == Some(r.ledger),
        r.ledger.loads.len() == 1 && r.ledger.loads[0].request == q,
        r.step == Step::Load(
            w.cta.contexts[32 * g + lane],
            z.xs[g].group.warp.threads[lane],
            r.live.xs[g].group.warp.threads[lane],
        ),
{
    hide(peers);
    hide(tile::request);
    hide(dispatch::coherent);
    hide(fixed);
    hide(issue::issue);
    hide(spec_step);
    hide(packet::service);
    hide(preserves);
    hide(placement::admissible);
    hide(resolve_target);
    reveal(available);
    let l = &d.launch;
    let p = d.placement;
    let b = w.cta;
    lemma_published(l, p, w);
    frame::lemma_prefix(l, p, w, w.after, prefix, z, 0, g);
    let h = Seq::<Step>::empty();
    assert(lift(l, b, z, g, lane) is Some);
    assert(generation::reached(d, h) == Some(Ledger { phase: d.initial, loads: Seq::empty() }));
    let result = produce(d, b, z, g, lane, h);
    assert(result is Some);
    let r = result->Some_0;
    lemma_produce(d, b, z, g, lane, h, r);
    r
}

} // verus!
