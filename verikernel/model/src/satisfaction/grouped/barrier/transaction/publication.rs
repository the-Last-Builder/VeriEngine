//! Publication of one fresh CTA mbarrier to the async proxy. The caller
//! must bind the initial live snapshot, vacant storage and schedule slices
//! to its execution, including exclusion of outstanding asynchronous writers.
//! Dispatch does not execute init or TMA. `producer` lifts issue separately
//! from publication; neither step completes a copy.
use super::*;
use crate::geometry::*;
use crate::satisfaction::grouped::{
    self,
    barrier::*,
    publication::{Access, Issue},
    realization::{
        dispatch::{self, run},
        packet, Live, Requests,
    },
    Group,
};
use crate::warp::rounds;
use phase::issue::{self, Issued};
use tile::binding::Binding;
use verimath_model::opspec::{semantics::InputState, OpSpec};

mod controls;
pub mod frame;
pub mod producer;
pub mod wait;

verus! {

/// Both endpoints are dynamic selections. In particular a second init of
/// the same address with identical counters has a different starting round.
pub ghost struct Publication {
    pub cta: Cta,
    pub choices: Requests,
    pub warp: int,
    pub lane: int,
    pub before: Live,
    pub prior: Option<phase::Phase>,
    pub init: Issued,
    pub initialized: Live,
    pub intervening: Seq<int>,
    pub fence: Live,
    pub after: Live,
}

/// The initializer takes `issue`; its peers may be on divergent control
/// edges, but none may silently execute a second storage operation. No
/// register, ideal value, access log or visit can be supplied by a callback.
pub open spec fn initialized(l: &CoreLaunch, p: Placement, w: Publication) -> bool {
    let b = w.cta;
    let g = w.warp;
    let x = w.before.xs[g];
    let u = x.group.warp;
    let v = w.initialized.xs[g].group.warp;
    let c = b.contexts[0];
    &&& eligible(b, w.before.xs, g) && dispatch::coherent(w.before)
    &&& grid_geometry(l) && b.warps * 32 == l.block[0] && c.target_arch == l.target_arch
    &&& c.coords.cta_x < grid_ctas(l) == c.coords.ncta_x
    &&& c.coords.cta_y == 0 && c.coords.cta_z == 0
    &&& c.coords.ncta_y == 1 && c.coords.ncta_z == 1
    &&& 0 <= w.lane < 32 && rounds::full(u) && rounds::full(v)
    &&& issue::issue(l, p, b.lines, u.threads[w.lane], w.prior) == Some(w.init)
    &&& w.init.delta is None && v.threads[w.lane] == w.init.post
    &&& forall|a: int|
        0 <= a < 32 && a != w.lane ==> {
            let s = #[trigger] u.threads[a];
            &&& spec_state_well_formed(s) && s.pc < b.lines.len() && !(b.lines[s.pc as int] is Inst)
            &&& spec_step(b.lines, b.contexts[32 * g + a], s) == StepOutcome::Next(v.threads[a])
        }
    &&& v.ideals == u.ideals && v.traces == u.traces
    &&& w.initialized == (Live {
        xs: w.before.xs.update(
            g,
            Local { group: Group { round: x.group.round + 1, warp: v, ..x.group }, ..x },
        ),
        ..w.before
    })
}

/// Shared records name two-byte halves, not bytes. Reserve the whole
/// object, even against reads, earlier aliases and same-value overwrites.
pub open spec fn reserved(seen: Map<Issue, Access>, address: int) -> bool {
    forall|i: Issue, v: int|
        #![trigger seen[i].reads.contains(v)]
        #![trigger seen[i].writes.dom().contains(v)]
        seen.dom().contains(i) && (seen[i].reads.contains(v) || seen[i].writes.dom().contains(v))
            ==> v + 2 <= address || address + 8 <= v
}

/// All services, including those by other warps. The physical dispatcher
/// cannot step over another init, arrival, wait or TMA. Its event history
/// is append-only; `frame::lemma_prefix` projects protection to every cut.
pub open spec fn preserves(
    l: &CoreLaunch,
    p: Placement,
    w: Publication,
    z: Live,
    s: Seq<int>,
    y: Live,
) -> bool {
    &&& dispatch::coherent(z)
    &&& run::steps(l, p, w.cta, w.choices, run::empty(z), s) matches Some(r) && r.live == y
    &&& reserved(y.seen, w.init.phase.address)
}

pub open spec fn published(l: &CoreLaunch, p: Placement, w: Publication) -> bool {
    let g = w.warp;
    &&& initialized(l, p, w)
    &&& preserves(l, p, w, w.initialized, w.intervening, w.fence)
    &&& packet::fetched(w.cta, w.fence.xs[g]) is FenceProxyAsyncSharedCta
    &&& packet::service(l, p, w.cta, w.choices, w.fence, g) == Some(w.after)
}

pub proof fn lemma_published(l: &CoreLaunch, p: Placement, w: Publication)
    requires
        published(l, p, w),
    ensures
        ({
            let b = w.cta;
            let g = w.warp;
            let x = w.before.xs[g];
            let s = x.group.warp.threads[w.lane];
            let inst = b.lines[s.pc as int]->Inst_inst;
            let f = w.fence.xs[g];
            let t = f.group.warp.threads[w.lane];
            let u = w.after.xs[g];
            let a = w.init.phase.address;
            &&& fixed(b) && 0 <= g < b.warps && 0 <= w.lane < 32
            &&& w.after.xs.len() == b.warps
            &&& b.contexts[32 * g + w.lane].coords.tid_x == 32 * g + w.lane
            &&& placement::admissible(l, p) && phase::valid(w.init.phase)
            &&& exists|id: u32| #[trigger] covers(l, p, id, a)
            &&& w.prior is None && s.pc < b.lines.len() && b.lines[s.pc as int] is Inst
            &&& inst is MbarrierInit && resolve_target(l, p, s, inst->MbarrierInit_target) == Some(
                a,
            )
            &&& w.init.phase == phase::start(a, inst->MbarrierInit_expected_arrivals as nat)
            &&& w.initialized.xs[g].group.warp.threads[w.lane] == spec_with_pc(s, s.pc + 1)
            &&& x.group.round < f.group.round && u.group.round == f.group.round + 1
            &&& eligible(b, w.fence.xs, g) && t.pc < b.lines.len()
            &&& b.lines[t.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::FenceProxyAsyncSharedCta,
            })
            &&& u.group.warp.threads[w.lane] == spec_with_pc(t, t.pc + 1)
            &&& u.visits == f.visits && w.after.seen == w.fence.seen
            &&& reserved(w.before.seen, a) && reserved(w.after.seen, a) && dispatch::coherent(
                w.after,
            )
        }),
{
    hide(spec_step);
    hide(issue::issue);
    hide(packet::service);
    hide(dispatch::coherent);
    hide(reserved);
    hide(run::steps);
    hide(placement::admissible);
    hide(resolve_target);
    let b = w.cta;
    let g = w.warp;
    let s = w.before.xs[g].group.warp.threads[w.lane];
    issue::lemma_issue(l, p, b.lines, s, w.prior, w.init);
    frame::lemma_participant(b, g, w.lane);
    frame::lemma_prefix(l, p, w, w.initialized, w.intervening, w.fence, 0, g);
    let z = w.fence;
    packet::frame::lemma_selection(l, p, b, w.choices, z, g, w.after);
    packet::frame::lemma_frame(l, p, b, w.choices, z, g, w.after, g, w.lane);
    packet::frame::lemma_event(l, p, b, w.choices, z, g, w.after);
    dispatch::lemma_frame(l, p, b, w.choices, z, g, w.after);
}

/// The same lane needs only program order. Otherwise require a subsequent
/// full release. Conservatively start its generation with no warp already
/// waiting, so all matching arrivals are recoverable within this suffix.
pub open spec fn available(
    l: &CoreLaunch,
    p: Placement,
    w: Publication,
    s: Seq<int>,
    z: Live,
    g: int,
    lane: int,
) -> bool {
    let k = w.after.xs[w.warp].visits.len();
    &&& published(l, p, w) && preserves(l, p, w, w.after, s, z)
    &&& eligible(w.cta, z.xs, g) && rounds::full(z.xs[g].group.warp) && 0 <= lane < 32
    &&& g != w.warp || lane != w.lane ==> {
        &&& k < z.xs[g].visits.len()
        &&& forall|h: int| 0 <= h < w.cta.warps ==> (#[trigger] w.after.xs[h]).visits.len() <= k
    }
}

/// Recover a reached BarSync for any chosen physical warp, including the
/// initializer and requester. Eligibility at the request binds all the
/// arrivals to this generation, not just to the same static instruction.
pub proof fn lemma_handoff(
    l: &CoreLaunch,
    p: Placement,
    w: Publication,
    s: Seq<int>,
    z: Live,
    g: int,
    lane: int,
    h: int,
) -> (j: int)
    requires
        available(l, p, w, s, z, g, lane),
        g != w.warp || lane != w.lane,
        0 <= h < w.cta.warps,
    ensures
        ({
            let b = w.cta;
            let k = w.after.xs[w.warp].visits.len() as int;
            let pc = z.xs[g].visits[k];
            &&& released(b, z.xs, k, pc) && 0 <= j < s.len() && s[j] == h
            &&& run::steps(l, p, b, w.choices, run::empty(w.after), s.take(j)) matches Some(r) && {
                let x = r.live.xs[h];
                &&& eligible(b, r.live.xs, h) && x.visits.len() == k
                &&& x.group.warp.threads[0].pc == pc
                &&& at_barrier(b.lines, grouped::members(b.contexts, h), x.group.warp)
                &&& run::steps(l, p, b, w.choices, run::empty(w.after), s.take(j + 1)) matches Some(
                    t,
                ) && t.live.xs[h] == step(b, h, x)
            }
        }),
{
    hide(published);
    hide(run::steps);
    hide(dispatch::coherent);
    hide(fixed);
    hide(at_barrier);
    hide(step);
    let k = w.after.xs[w.warp].visits.len() as int;
    assert(released(w.cta, z.xs, k, z.xs[g].visits[k]));
    let r = run::empty(w.after);
    let u = run::steps(l, p, w.cta, w.choices, r, s)->Some_0;
    run::lemma_reached(l, p, w.cta, w.choices, r, s, u);
    frame::lemma_arrival(l, p, w.cta, w.choices, r, s, u, h, k)
}

/// Re-evaluate the descriptor, coordinates and barrier at the requesting
/// thread. This licenses neither the destination bytes nor a wait result.
pub open spec fn request(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    w: Publication,
    s: Seq<int>,
    z: Live,
    g: int,
    lane: int,
) -> Option<tile::Request> {
    if available(l, p, w, s, z, g, lane) {
        match tile::request(
            op,
            inp,
            l,
            b,
            p,
            w.cta.lines,
            w.cta.contexts[32 * g + lane],
            z.xs[g].group.warp.threads[lane],
        ) {
            Some(q) if q.barrier == Some(w.init.phase.address) => Some(q),
            _ => None,
        }
    } else {
        None
    }
}

pub proof fn lemma_request(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    w: Publication,
    s: Seq<int>,
    z: Live,
    g: int,
    lane: int,
    q: tile::Request,
)
    requires
        request(op, inp, l, b, p, w, s, z, g, lane) == Some(q),
    ensures
        available(l, p, w, s, z, g, lane),
        ({
            let c = w.cta;
            let ctx = c.contexts[32 * g + lane];
            let x = z.xs[g];
            let t = x.group.warp.threads[lane];
            let a = w.init.phase.address;
            let k = w.after.xs[w.warp].visits.len() as int;
            &&& ctx.coords.tid_x == 32 * g + lane
            &&& tile::request(op, inp, l, b, p, c.lines, ctx, t) == Some(q)
            &&& t.pc < c.lines.len() && c.lines[t.pc as int] is Inst
            &&& c.lines[t.pc as int]->Inst_inst is TmaLoadG2S
            &&& resolve_target(l, p, t, c.lines[t.pc as int]->Inst_inst->TmaLoadG2S_mbar) == Some(a)
            &&& q.barrier == Some(a) && (a + 8 <= q.shared || q.shared + q.bytes() <= a)
            &&& if g == w.warp && lane == w.lane {
                w.fence.xs[g].group.round < x.group.round
            } else {
                0 <= k < x.visits.len() && released(c, z.xs, k, x.visits[k])
            }
        }),
{
    hide(published);
    hide(preserves);
    hide(tile::request);
    hide(tile::Request::supported);
    hide(tile::binding::descriptor);
    hide(tile::contains);
    hide(tile::owns);
    hide(tile::operands);
    hide(placement::admissible);
    hide(covers);
    hide(resolve_target);
    hide(released);
    hide(fixed);
    hide(dispatch::coherent);
    hide(run::steps);
    hide(at_barrier);
    hide(step);
    hide(reserved);
    let c = w.cta;
    let t = z.xs[g].group.warp.threads[lane];
    frame::lemma_participant(c, g, lane);
    tile::lemma_request(op, inp, l, b, p, c.lines, c.contexts[32 * g + lane], t, q);
    if g == w.warp && lane == w.lane {
        lemma_published(l, p, w);
        frame::lemma_prefix(l, p, w, w.after, s, z, 0, g);
    } else {
        lemma_handoff(l, p, w, s, z, g, lane, g);
    }
}

} // verus!
