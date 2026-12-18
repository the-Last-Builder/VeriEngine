//! Project the first G2S after a fresh publication onto the same generation
//! and byte interval. The copy is observable only after full payment. This
//! is an observation cut, not a requirement for atomic hardware transfers.
//! The run must supply all occurrences, continuity of executing threads,
//! barrier-storage exclusion, and the correspondence between both projections.
use super::*;
use crate::satisfaction::grouped::realization::Live;
use phase::credit::{
    self,
    history::{self, generation::*, Step},
    Ledger, Ticket,
};
use publication::Publication;
use tile::{
    payload::{
        self,
        lifetime::{self, Access},
        Images,
    },
    Request,
};
use vstd::set_lib::*;

pub mod arrival;
mod controls;

verus! {

/// End of the actual post-fence dispatch prefix, before advancing the requester.
pub ghost struct Fetch {
    pub publication: Publication,
    pub prefix: Seq<int>,
    pub live: Live,
    pub warp: int,
    pub lane: int,
}

impl Fetch {
    pub open spec fn ctx(self) -> ThreadContext {
        self.publication.cta.contexts[32 * self.warp + self.lane]
    }

    pub open spec fn thread(self) -> ThreadState {
        self.live.xs[self.warp].group.warp.threads[self.lane]
    }

    pub open spec fn step(self) -> Step {
        let s = self.thread();
        Step::Load(self.ctx(), s, spec_with_pc(s, s.pc + 1))
    }

    pub open spec fn request(self, g: Projection) -> Option<Request> {
        let w = self.publication;
        if g.lines == w.cta.lines && g.initial == w.init.phase {
            publication::request(
                &g.op,
                &g.inp,
                &g.launch,
                g.binding,
                g.placement,
                w,
                self.prefix,
                self.live,
                self.warp,
                self.lane,
            )
        } else {
            None
        }
    }
}

/// Issue appends a ticket. It neither pays debt nor exposes the destination.
pub proof fn lemma_issue(g: Projection, a: Fetch, q: Request) -> (x: Ledger)
    requires
        a.request(g) == Some(q),
    ensures
        ({
            let w = a.publication;
            let s = a.thread();
            let ctx = a.ctx();
            let b = g.initial;
            let load = x.loads[0];
            &&& g.lines == w.cta.lines && b == w.init.phase && phase::valid(b)
            &&& b == phase::start(b.address, b.expected)
            &&& publication::available(&g.launch, g.placement, w, a.prefix, a.live, a.warp, a.lane)
            &&& ctx.coords.tid_x == 32 * a.warp + a.lane
            &&& tile::request(&g.op, &g.inp, &g.launch, g.binding, g.placement, g.lines, ctx, s)
                == Some(q)
            &&& q.supported() && q.barrier == Some(b.address)
            &&& q.shared + q.bytes() <= b.address || b.address + 8 <= q.shared
            &&& reached(g, seq![a.step()]) == Some(x) && x.phase == b && x.loads.len() == 1
            &&& load.request == q && load.pc == s.pc && load.ticket == (Ticket {
                issuer: ctx.coords,
                ordinal: 0,
                address: b.address,
                generation: b.generation,
            })
            &&& load.due == set_int_range(0, q.bytes()) && credit::outstanding(x.loads) == q.bytes()
                > 0
            &&& history::paid(seq![a.step()], 0) == (Set::<int>::empty(), 0nat)
        }),
{
    hide(publication::request);
    hide(publication::initialized);
    hide(publication::preserves);
    hide(tile::request);
    hide(Request::supported);
    hide(history::source);
    let w = a.publication;
    let l = &g.launch;
    let p = g.placement;
    let t = a.thread();
    let c = a.ctx();
    publication::lemma_request(
        &g.op,
        &g.inp,
        l,
        g.binding,
        p,
        w,
        a.prefix,
        a.live,
        a.warp,
        a.lane,
        q,
    );
    publication::lemma_published(l, p, w);
    let empty = Ledger { phase: g.initial, loads: Seq::empty() };
    let (x, _) = credit::issue_load(&g.op, &g.inp, l, g.binding, p, g.lines, c, t, empty)->Some_0;
    let post = spec_with_pc(t, t.pc + 1);
    credit::lemma_issue_load(&g.op, &g.inp, l, g.binding, p, g.lines, c, t, empty, x, post);
    reveal_with_fuel(history::replay, 2);
    reveal_with_fuel(history::paid, 2);
    x
}

// Later arrivals, other loads and partial completions change the ledger,
// but not the issuing occurrence. No equality on unpaid byte sets is needed.
proof fn lemma_first(g: Projection, h: Seq<Step>, x: Ledger, y: Ledger)
    requires
        h.len() > 0,
        reached(g, seq![h[0]]) == Some(x),
        x.loads.len() == 1,
        reached(g, h) == Some(y),
    ensures
        y.loads.len() > 0,
        y.loads[0].request == x.loads[0].request,
        y.loads[0].ticket == x.loads[0].ticket,
        y.loads[0].pc == x.loads[0].pc,
    decreases h.len(),
{
    hide(tile::request);
    hide(phase::issue::issue);
    hide(phase::change);
    if h.len() == 1 {
        assert(h =~= seq![h[0]]);
    } else {
        let pre = h.drop_last();
        assert(pre[0] == h[0]);
        let z = reached(g, pre)->Some_0;
        lemma_first(g, pre, x, z);
        match h.last() {
            Step::Load(_, _, _) => {
                assert(y.loads[0] == z.loads[0]);
            },
            Step::Complete(f) => {
                let i = f.ticket.ordinal as int;
                if i != 0 {
                    assert(y.loads[0] == z.loads[0]);
                }
            },
            _ => {},
        }
    }
}

/// Bind complete payment to this initiating PC and issuer. A later load at
/// the same PC and address has a different ordinal, even with identical data.
pub proof fn lemma_paid(g: Projection, a: Fetch, q: Request, h: Seq<Step>) -> (y: Ledger)
    requires
        a.request(g) == Some(q),
        h.len() > 0 && h[0] == a.step(),
        complete(g, h),
    ensures
        reached(g, h) == Some(y),
        y.phase == (phase::Phase { generation: 1, observed: false, ..g.initial }),
        y.loads.len() > 0 && credit::outstanding(y.loads) == 0,
        ({
            let load = y.loads[0];
            &&& load.request == q && load.pc == a.thread().pc
            &&& load.ticket == (Ticket {
                issuer: a.ctx().coords,
                ordinal: 0,
                address: g.initial.address,
                generation: 0,
            })
            &&& load.due == Set::<int>::empty()
            &&& history::paid(h, 0) == (set_int_range(0, q.bytes()), q.bytes() as nat)
            &&& forall|f: credit::Fragment|
                f.ticket == load.ticket ==> !(#[trigger] credit::enabled(y, f))
        }),
{
    hide(Fetch::request);
    hide(history::replay);
    hide(history::paid);
    hide(history::source);
    hide(publication::available);
    hide(complete);
    hide(tile::request);
    hide(Request::supported);
    let x = lemma_issue(g, a, q);
    let y = lemma_close(g, h);
    lemma_first(g, h, x, y);
    history::lemma_receipt(
        &g.op,
        &g.inp,
        &g.launch,
        g.binding,
        g.placement,
        g.lines,
        g.initial,
        h,
        y,
        0,
    );
    y
}

/// The physical retry at a reached participant. The enclosing execution
/// supplies its thread snapshot. The generation number is not a PTX operand.
pub proof fn lemma_wait(
    g: Projection,
    a: Fetch,
    q: Request,
    h: Seq<Step>,
    i: int,
    rank: int,
    s: ThreadState,
    target: MbarTarget,
    parity: ParityOperand,
    pred: Pred,
    reported: bool,
) -> (x: Ledger)
    requires
        a.request(g) == Some(q),
        h.len() > 0 && h[0] == a.step(),
        funded(g, h),
        0 <= i <= h.len(),
        reached(g, h.take(i)) is Some,
        0 <= rank < a.publication.cta.contexts.len(),
        a.publication.cta.contexts[rank].target_arch == g.launch.target_arch,
        wait_layout(g.lines, s.pc),
        g.lines[s.pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity { target, parity, pred },
        }),
        spec_state_well_formed(s),
        pred.id < s.p.len(),
        resolve_target(&g.launch, g.placement, s, target) == Some(g.initial.address),
        resolve_parity(s, parity) == Some(0),
    ensures
        reached(g, h.take(i)) == Some(x),
        ({
            let ctx = a.publication.cta.contexts[rank];
            let r = phase::poll(&g.launch, g.placement, g.lines, ctx, s, x.phase, reported);
            &&& r is Some <==> !reported || (i == h.len() && complete(g, h))
            &&& r matches Some((next, post)) ==> {
                &&& next == (phase::Phase { observed: x.phase.observed || reported, ..x.phase })
                &&& post == spec_with_pc(
                    spec_set_p(s, pred.id, reported),
                    if reported {
                        s.pc + 3
                    } else {
                        s.pc
                    },
                )
                &&& reported ==> next.generation == 1 && next.observed && x.loads.len() > 0
                    && x.loads[0].request == q && history::paid(h, 0).0 == set_int_range(
                    0,
                    q.bytes(),
                ) && history::paid(h, 0).1 == q.bytes() && credit::outstanding(x.loads) == 0
            }
        }),
{
    hide(history::replay);
    hide(history::paid);
    hide(Fetch::request);
    hide(tile::request);
    hide(publication::available);
    hide(phase::poll);
    hide(wait_layout);
    hide(resolve_target);
    hide(resolve_parity);
    hide(spec_state_well_formed);
    hide(funded);
    hide(suffix);
    hide(credit::outstanding);
    lemma_issue(g, a, q);
    let x = lemma_prefix(g, h, i);
    if i == h.len() {
        assert(h.take(i) =~= h);
    }
    assert(x.phase.generation == 1 <==> i == h.len() && complete(g, h));
    if x.phase.generation == 1 {
        lemma_paid(g, a, q, h);
    }
    phase::lemma_poll(
        &g.launch,
        g.placement,
        g.lines,
        a.publication.cta.contexts[rank],
        s,
        x.phase,
        0,
        reported,
        target,
        parity,
        pred,
    );
    x
}

/// One service cut for the marked ticket. Its own pending interval is the
/// interval being protected, so the access stream lists *other* contenders.
/// Include each later issue on this object, not only those already serviced.
pub open spec fn interval(
    g: Projection,
    q: Request,
    h: Seq<Step>,
    events: Seq<Access>,
    images: Seq<Images>,
) -> bool {
    &&& lifetime::continuous(events, images) && lifetime::clear(q, events)
    &&& forall|j: int|
        0 < j < h.len() ==> match #[trigger] h[j] {
            Step::Load(ctx, t, _) => tile::request(
                &g.op,
                &g.inp,
                &g.launch,
                g.binding,
                g.placement,
                g.lines,
                ctx,
                t,
            ) matches Some(r) && events.contains(Access::Pending(r)),
            _ => true,
        }
    &&& forall|i: int, write: bool, addr: int|
        0 <= i < events.len() && g.initial.address <= addr < g.initial.address + 8
            ==> !#[trigger] lifetime::claims(events[i], true, write, addr)
}

// Every other fetched transfer on the barrier protects the shared side of
// its own request. No two requests may count the same destination bytes,
// even when both would supply the same value or would zero-fill them.
pub proof fn lemma_separate(
    g: Projection,
    q: Request,
    h: Seq<Step>,
    events: Seq<Access>,
    images: Seq<Images>,
    j: int,
    r: Request,
    b: int,
)
    requires
        interval(g, q, h, events, images),
        q.barrier == Some(g.initial.address),
        0 < j < h.len(),
        match h[j] {
            Step::Load(ctx, t, _) => tile::request(
                &g.op,
                &g.inp,
                &g.launch,
                g.binding,
                g.placement,
                g.lines,
                ctx,
                t,
            ) == Some(r),
            _ => false,
        },
        payload::touched(q, true).contains(b),
    ensures
        !payload::touched(r, r.barrier is Some).contains(b),
{
    hide(lifetime::continuous);
    hide(tile::request);
    hide(payload::touched);
    assert(events.contains(Access::Pending(r)));
    let i = choose|i: int| 0 <= i < events.len() && events[i] == Access::Pending(r);
    assert(!lifetime::conflict(q, events[i], true, b));
}

// The barrier's eight metadata bytes have an independent lifetime. A frame
// on source and destination alone would not exclude a barrier overwrite.
proof fn lemma_barrier_frame(
    g: Projection,
    q: Request,
    h: Seq<Step>,
    events: Seq<Access>,
    images: Seq<Images>,
    post: Images,
    b: int,
)
    requires
        interval(g, q, h, events, images),
        q.supported(),
        q.barrier == Some(g.initial.address),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        q.shared + q.bytes() <= g.initial.address || g.initial.address + 8 <= q.shared,
        g.initial.address <= b < g.initial.address + 8,
        forall|u: int|
            !payload::touched(q, true).contains(u) ==> #[trigger] crate::effects::byte_unchanged(
                images[events.len() as int].shared,
                post.shared,
                u,
            ),
    ensures
        crate::effects::byte_unchanged(images[0].shared, post.shared, b),
{
    hide(lifetime::clear);
    hide(lifetime::continuous);
    hide(lifetime::claims);
    hide(payload::touched);
    hide(tile::request);
    lifetime::lemma_untouched(events, images, events.len() as int, true, b);
    payload::lemma_shared(q, b);
    assert(!payload::touched(q, true).contains(b));
    assert(crate::effects::byte_unchanged(images[events.len() as int].shared, post.shared, b));
}

/// The exact input snapshot is the issuing thread's memory. The destination
/// is the current image at the cut, not the issue image. Payment alone never
/// supplies bytes, grants permission or permits an intervening reader.
pub proof fn lemma_release(
    g: Projection,
    a: Fetch,
    q: Request,
    h: Seq<Step>,
    events: Seq<Access>,
    images: Seq<Images>,
) -> (post: Images)
    requires
        a.request(g) == Some(q),
        h.len() > 0 && h[0] == a.step(),
        complete(g, h),
        interval(g, q, h, events, images),
        images[0].global == a.thread().mem,
        images[0].bounded() && images[events.len() as int].bounded(),
        payload::permitted(&g.op, q),
        payload::touched(q, false).subset_of(images[0].global.dom()),
    ensures
        ({
            let now = images[events.len() as int];
            let x = reached(g, h)->Some_0;
            &&& reached(g, h) == Some(x) && x.phase.generation == 1 && !x.phase.observed
            &&& x.loads.len() > 0 && x.loads[0].request == q && credit::outstanding(x.loads) == 0
            &&& history::paid(h, 0).0 == set_int_range(0, q.bytes()) && history::paid(h, 0).1
                == q.bytes()
            &&& q.supported() && q.barrier == Some(g.initial.address)
            &&& 0 <= q.shared && q.shared + q.bytes() <= 4294967296
            &&& payload::stable(q, images[0], now)
            &&& payload::service(
                &g.op,
                &g.inp,
                &g.launch,
                g.binding,
                g.placement,
                g.lines,
                a.ctx(),
                a.thread(),
                images[0].shared,
                now,
            ) == Some((q, post))
            &&& post == payload::after(q, now) && post.bounded() && post.global == now.global
            &&& lifetime::frame(now, Access::Service(q), post)
            &&& payload::writes(q, now).dom() == payload::touched(q, true)
            &&& post.shared.dom() == now.shared.dom().union(payload::touched(q, true))
            &&& forall|b: int|
                g.initial.address <= b < g.initial.address + 8
                    ==> #[trigger] crate::effects::byte_unchanged(images[0].shared, post.shared, b)
            &&& forall|b: int|
                !payload::touched(q, true).contains(b)
                    ==> #[trigger] crate::effects::byte_unchanged(now.shared, post.shared, b)
        }),
{
    hide(complete);
    hide(history::replay);
    hide(history::paid);
    hide(Fetch::request);
    hide(publication::available);
    hide(tile::request);
    hide(Request::supported);
    hide(payload::permitted);
    hide(payload::service);
    hide(payload::stable);
    hide(payload::touched);
    hide(payload::writes);
    hide(payload::after);
    hide(Images::bounded);
    hide(lifetime::frame);
    hide(lifetime::clear);
    hide(lifetime::continuous);
    hide(lifetime::claims);
    let now = images[events.len() as int];
    lemma_issue(g, a, q);
    lemma_paid(g, a, q, h);
    assert(images[0] == (Images { global: a.thread().mem, shared: images[0].shared }));
    lifetime::lemma_fetched_service(
        &g.op,
        &g.inp,
        &g.launch,
        g.binding,
        g.placement,
        g.lines,
        a.ctx(),
        a.thread(),
        images[0].shared,
        q,
        events,
        images,
        now,
    );
    let post = payload::after(q, now);
    assert forall|b: int|
        g.initial.address <= b < g.initial.address
            + 8 implies #[trigger] crate::effects::byte_unchanged(
        images[0].shared,
        post.shared,
        b,
    ) by {
        lemma_barrier_frame(g, q, h, events, images, post, b);
    }
    post
}

} // verus!
