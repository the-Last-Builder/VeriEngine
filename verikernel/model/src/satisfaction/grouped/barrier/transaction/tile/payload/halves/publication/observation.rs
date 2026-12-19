//! The synchronized positive attempt at a paid cut, not the register-only
//! projection of staggered exits. Replay owes the actual fetch, intervening
//! steps, this choice of reports and the dispatch suffix in one execution.
//! It must project every contender and exclude intervening reinitialization,
//! reuse and unrecorded generation crossings; endpoint equality is not a run.
use super::*;
use init_log::wait::{self, convergence};
use verimath_model::analysis::Cut as RealCut;

mod controls;
pub mod handoff;
pub mod regions;
pub mod vote;

verus! {

/// Byte projections on either side of issue. Neither the observing thread
/// nor its successor state is a field of this history.
pub ghost struct ByteHistory {
    pub prior: Seq<lifetime::Access>,
    pub before: Seq<Images>,
    pub events: Seq<lifetime::Access>,
    pub images: Seq<Images>,
    pub old: Map<int, RealCut>,
}

impl ByteHistory {
    pub open spec fn cut(self, g: Projection, w: wait::Cut, lane: int) -> Cut {
        Cut {
            wait: w.visit(lane),
            warp: w.warp,
            lane,
            live: vote::unanimous(g, w)->Some_0.live,
            prior: self.prior,
            before: self.before,
            events: self.events,
            images: self.images,
            old: self.old,
        }
    }

    /// From the bound CTA input through the end of the payment history.
    /// The two streams meet at the fetch image. The second includes other
    /// pending requests, even when the shared access log does not grow.
    pub open spec fn protected(self, g: Projection, a: Fetch, q: Request, w: wait::Cut) -> bool {
        &&& release::preserved(q, self.prior, self.before)
        &&& self.before[0].global == a.publication.cta.init.mem
        &&& self.before[self.prior.len() as int] == self.images[0]
        &&& operation::interval(g, q, w.history, self.events, self.images)
        &&& self.images[0].global == a.thread().mem && self.images[0].bounded()
        &&& self.images[self.events.len() as int].bounded()
    }

    /// Compute the starting state of the reader suffix without assuming
    /// publication succeeded or accepting a proposed record from the reader.
    pub open spec fn inserted(self, g: Projection, a: Fetch, q: Request, w: wait::Cut) -> Live {
        let z = vote::unanimous(g, w)->Some_0.live;
        let e = record(q, after(q, self.images[self.events.len() as int]), epoch(a));
        Live { seen: z.seen.insert(key(a), e), ..z }
    }
}

/// Simple producer path: no new synchronous shared accesses up to the try.
/// The original load round has committed, even if another warp polls. Keep
/// prior half-accesses, including live readers from this same CTA epoch.
pub open spec fn continuity(a: Fetch, q: Request, w: wait::Cut) -> bool {
    let z = a.live;
    let y = w.live;
    &&& w.cta == a.publication.cta && y.seen == z.seen
    &&& z.xs[a.warp].group.round < y.xs[a.warp].group.round
    &&& forall|h: int|
        0 <= h < z.xs.len() ==> {
            let x = #[trigger] y.xs[h];
            &&& x.visits == z.xs[h].visits && x.visits.len() == epoch(a)
            &&& z.xs[h].group.round <= x.group.round
        }
    &&& forall|i: Issue| z.seen.dom().contains(i) ==> (#[trigger] z.seen[i]).generation <= epoch(a)
    &&& forall|i: Issue, b: int|
        #![trigger z.seen[i].reads.contains(b)]
        #![trigger z.seen[i].writes.dom().contains(b)]
        z.seen.dom().contains(i) && (z.seen[i].reads.contains(b) || z.seen[i].writes.dom().contains(
            b,
        )) ==> 0 <= b && b % 2 == 0 && b + 2 <= 4294967296
    &&& shared_log::clear(z.seen, epoch(a), Set::empty(), keys(q))
}

/// Inputs from the reached prefix and paid history, independent of any
/// reader, report, insertion or proposed payload.
#[verifier::opaque]
pub open spec fn evidence(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
) -> bool {
    &&& a.request(g) == Some(q) && q.dtype == Storage::Bf16
    &&& vote::paid(g, w) && 0 <= lane < 32
    &&& w.history.len() > 0 && w.history[0] == a.step()
    &&& continuity(a, q, w) && bytes.protected(g, a, q, w)
    &&& input_valid(&g.op, &g.inp) && readable_buffer(&g.op, q.desc.map.buf_id as int)
    &&& arguments::bound(&g.op, &g.inp, &g.launch, g.binding, a.ctx(), a.publication.cta.init.mem)
}

pub open spec fn published(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
) -> bool {
    let r = vote::unanimous(g, w)->Some_0;
    let c = bytes.cut(g, w, lane);
    &&& vote::unanimous(g, w) == Some(r) && r.outcome is Release
    &&& r.live == c.live && r.ledger.phase == reuse::at(g, 1).initial
    &&& phase::credit::outstanding(r.ledger.loads) == 0
    &&& c.observed(g, a) && reuse::linked(g, c.wait, r.ledger.phase)
    &&& vacant(a, q, r.live) && c.ready(g, a, q) && c.delivered(g, a, q)
    &&& c.publish(g, a, q) == Some(bytes.inserted(g, a, q, w))
    &&& q.allocation.base == a.ctx().params_u64[q.desc.map.buf_id]
}

/// No reader or suffix assumption enters the derivation of the record.
pub proof fn lemma_bind(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
)
    requires
        evidence(g, a, q, w, lane, bytes),
    ensures
        published(g, a, q, w, lane, bytes),
{
    hide(Fetch::request);
    hide(generation::complete);
    hide(reuse::linked);
    hide(Cut::observed);
    hide(Cut::ready);
    hide(Cut::delivered);
    hide(vacant);
    hide(arguments::bound);
    hide(input_valid);
    hide(release::preserved);
    hide(operation::interval);
    hide(record);
    hide(after);
    reveal(evidence);
    let r = vote::lemma_observe(g, a, w, lane, bytes);
    vote::lemma_vacant(g, a, q, w, r.live);
    lemma_bound(g, a, q, bytes.cut(g, w, lane));
}

} // verus!
