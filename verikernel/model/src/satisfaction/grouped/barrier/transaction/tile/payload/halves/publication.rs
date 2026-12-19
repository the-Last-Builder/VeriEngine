//! Deferred insertion of the first BF16 G2S, not a dispatch rule for TMA.
//! Replay owes one enclosing run: the actual fetch, all credit and byte
//! occurrences (including pending, failed and same-value contenders), and
//! thread continuity through the successful poll. `live` is that cut with
//! only this ticket's record deferred. Replay must cover every other shared
//! attempt, protect the object and both bytes of each half against aliases
//! and reuse, and exclude generation crossings even in unprojected steps.
//! Matching snapshots alone do not establish any of those obligations.
//! `reader` checks the subsequent physical dispatch suffix, not a prediction
//! of the release. The caller must use the run's actual suffix and reader.
use super::*;
use crate::satisfaction::grouped::{
    barrier::{
        self,
        transaction::{
            operation::{self, Fetch},
            phase::{
                self,
                credit::history::generation::{
                    self,
                    reuse::{self, Visit},
                    Projection,
                },
            },
            publication as init_log,
            tile::binding::arguments,
        },
    },
    publication::{self as shared_log, Issue},
    realization::{
        dispatch::{self, run},
        Live,
    },
};
use verimath_model::analysis::Cut as RealCut;

mod controls;
pub mod observation;
pub mod reader;

verus! {

pub open spec fn key(a: Fetch) -> Issue {
    (a.warp, a.live.xs[a.warp].group.round)
}

pub open spec fn epoch(a: Fetch) -> nat {
    a.live.xs[a.warp].visits.len()
}

/// Keep all earlier records, including outstanding readers in this epoch.
/// No warp has arrived at the publishing BarSync yet. A second lane of the
/// same warp round cannot claim this key, even for a disjoint destination.
pub open spec fn vacant(a: Fetch, q: Request, z: Live) -> bool {
    let k = epoch(a);
    &&& dispatch::coherent(z) && z.xs.len() == a.live.xs.len() && 0 <= a.warp < z.xs.len()
    &&& key(a).1 < z.xs[a.warp].group.round
    &&& forall|h: int|
        0 <= h < z.xs.len() ==> {
            let x = #[trigger] z.xs[h];
            &&& x.visits == a.live.xs[h].visits && x.visits.len() == k
            &&& a.live.xs[h].group.round <= x.group.round
        }
    &&& forall|i: Issue| #[trigger]
        a.live.seen.dom().contains(i) ==> z.seen.get(i) == Some(a.live.seen[i])
    &&& forall|i: Issue|
        z.seen.dom().contains(i) ==> {
            &&& (#[trigger] z.seen[i]).generation <= k
            &&& !a.live.seen.dom().contains(i) ==> z.seen[i].generation == k
                && a.live.xs[i.0].group.round <= i.1
        }
    &&& forall|i: Issue, b: int|
        #![trigger z.seen[i].reads.contains(b)]
        #![trigger z.seen[i].writes.dom().contains(b)]
        z.seen.dom().contains(i) && (z.seen[i].reads.contains(b) || z.seen[i].writes.dom().contains(
            b,
        )) ==> 0 <= b && b % 2 == 0 && b + 2 <= 4294967296
    &&& !z.seen.dom().contains(key(a))
    &&& init_log::reserved(z.seen, a.publication.init.phase.address)
    &&& shared_log::clear(z.seen, k, Set::empty(), keys(q))
}

pub ghost struct Cut {
    pub wait: Visit,
    pub warp: int,
    pub lane: int,
    pub live: Live,
    pub prior: Seq<lifetime::Access>,
    pub before: Seq<Images>,
    pub events: Seq<lifetime::Access>,
    pub images: Seq<Images>,
    pub old: Map<int, RealCut>,
}

impl Cut {
    pub open spec fn now(self) -> Images {
        self.images[self.events.len() as int]
    }

    /// Require the actual positive transition at this participant, not just
    /// a phase for which a retry *could* have succeeded.
    pub open spec fn observed(self, g: Projection, a: Fetch) -> bool {
        let v = self.wait;
        let x = generation::reached(g, v.history)->Some_0;
        let t = self.live.xs[self.warp].group.warp.threads;
        &&& v.waiting(g) && 0 <= self.warp < self.live.xs.len() && 0 <= self.lane < 32
        &&& 32 * self.warp + self.lane < a.publication.cta.contexts.len() && t.len() == 32
        &&& v.ctx == a.publication.cta.contexts[32 * self.warp + self.lane]
        &&& phase::poll(&g.launch, g.placement, g.lines, v.ctx, v.pre, x.phase, true) matches Some(
            (_, post),
        ) && post == t[self.lane]
    }

    /// The reached control and storage interval, independent of how the
    /// initial global bytes were realized.
    pub open spec fn interval(self, g: Projection, a: Fetch, q: Request) -> bool {
        let h = self.wait.history;
        &&& a.request(g) == Some(q) && q.dtype == Storage::Bf16
        &&& h.len() > 0 && h[0] == a.step() && generation::complete(g, h) && self.observed(g, a)
        &&& input_valid(&g.op, &g.inp) && readable_buffer(&g.op, q.desc.map.buf_id as int)
        &&& operation::interval(g, q, h, self.events, self.images)
        &&& self.images[0].global == a.thread().mem && self.images[0].bounded()
            && self.now().bounded()
        &&& release::preserved(q, self.prior, self.before)
        &&& self.before[0].global == a.publication.cta.init.mem
        &&& self.before[self.prior.len() as int] == self.images[0]
        &&& vacant(a, q, self.live)
    }

    pub open spec fn ready(self, g: Projection, a: Fetch, q: Request) -> bool {
        self.interval(g, a, q) && initialized(q, &g.inp, a.publication.cta.init.mem)
    }

    /// The access belongs to the old issue round, not the polling thread or
    /// service round. Insertion changes neither the locals nor their visits.
    pub open spec fn publish(self, g: Projection, a: Fetch, q: Request) -> Option<Live> {
        if self.ready(g, a, q) {
            let e = record(q, after(q, self.now()), epoch(a));
            Some(Live { seen: self.live.seen.insert(key(a), e), ..self.live })
        } else {
            None
        }
    }

    pub open spec fn delivered(self, g: Projection, a: Fetch, q: Request) -> bool {
        let now = self.now();
        let post = after(q, now);
        let e = record(q, post, epoch(a));
        &&& service(
            &g.op,
            &g.inp,
            &g.launch,
            g.binding,
            g.placement,
            g.lines,
            a.ctx(),
            a.thread(),
            self.images[0].shared,
            now,
        ) == Some((q, post))
        &&& post.bounded() && post.global == now.global && frame(q, now, post, self.old, e)
        &&& forall|i: int|
            0 <= i < q.count() ==> #[trigger] cell(q, &g.inp, self.images[0], now, post, e, i)
    }
}

/// For a typed vector launch the original source image is a consequence of
/// the pointer binding. No separate assertion about the tile payload is needed.
pub proof fn lemma_bound(g: Projection, a: Fetch, q: Request, c: Cut)
    requires
        c.interval(g, a, q),
        arguments::bound(&g.op, &g.inp, &g.launch, g.binding, a.ctx(), a.publication.cta.init.mem),
    ensures
        c.ready(g, a, q),
        c.publish(g, a, q) is Some && c.delivered(g, a, q),
        q.allocation.base == a.ctx().params_u64[q.desc.map.buf_id],
{
    hide(Fetch::request);
    hide(Fetch::ctx);
    hide(Fetch::thread);
    hide(Cut::observed);
    hide(Cut::publish);
    hide(Cut::delivered);
    hide(operation::interval);
    hide(release::preserved);
    hide(generation::complete);
    hide(vacant);
    hide(arguments::bound);
    hide(initialized);
    hide(input_valid);
    hide(readable_buffer);
    hide(request);
    operation::lemma_issue(g, a, q);
    arguments::input::lemma_source(
        &g.op,
        &g.inp,
        &g.launch,
        g.binding,
        g.placement,
        a.ctx(),
        a.publication.cta.init.mem,
        g.lines,
        a.thread(),
        q,
    );
    lemma_publish(g, a, q, c);
}

proof fn lemma_insert(a: Fetch, q: Request, z: Live, e: Access)
    requires
        vacant(a, q, z),
        q.supported() && q.dtype == Storage::Bf16 && q.barrier == Some(
            a.publication.init.phase.address,
        ),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        q.shared + q.bytes() <= a.publication.init.phase.address || a.publication.init.phase.address
            + 8 <= q.shared,
        e.generation == epoch(a) && e.reads == Set::<int>::empty() && e.writes.dom() == keys(q),
    ensures
        ({
            let s = z.seen.insert(key(a), e);
            &&& !z.seen.dom().contains(key(a))
            &&& dispatch::coherent(Live { seen: s, ..z }) && init_log::reserved(
                s,
                a.publication.init.phase.address,
            )
            &&& shared_log::bits(s, epoch(a)) == shared_log::bits(z.seen, epoch(a))
            &&& shared_log::ideals(s, epoch(a)) == shared_log::ideals(z.seen, epoch(a))
        }),
{
    hide(Request::supported);
    hide(keys);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    hide(shared_log::clear);
    hide(shared_log::separated);
    let i = key(a);
    let k = epoch(a);
    let s = z.seen.insert(i, e);
    let b = a.publication.init.phase.address;
    shared_log::lemma_add(z.seen, i, e);
    assert forall|j: Issue| #[trigger] s.dom().contains(j) implies 0 <= j.0 < z.xs.len() && j.1
        < z.xs[j.0].group.round by {
        if j != i {
            assert(z.seen.dom().contains(j));
        }
    }
    assert forall|j: Issue, v: int|
        #![trigger s[j].reads.contains(v)]
        #![trigger s[j].writes.dom().contains(v)]
        s.dom().contains(j) && (s[j].reads.contains(v) || s[j].writes.dom().contains(v)) implies v
        + 2 <= b || b + 8 <= v by {
        if j == i {
            lemma_key(q, v);
        } else {
            assert(z.seen[j].reads.contains(v) || z.seen[j].writes.dom().contains(v));
        }
    }
    shared_log::lemma_images(z.seen, s, k);
}

proof fn lemma_observation(g: Projection, a: Fetch, q: Request, c: Cut)
    requires
        a.request(g) == Some(q),
        generation::complete(g, c.wait.history),
        c.observed(g, a),
    ensures
        g.initial.generation == 0 && reuse::linked(g, c.wait, reuse::at(g, 1).initial),
        g.initial == a.publication.init.phase,
        q.shared + q.bytes() <= g.initial.address || g.initial.address + 8 <= q.shared,
{
    hide(Fetch::request);
    hide(Fetch::thread);
    hide(Fetch::step);
    hide(phase::credit::outstanding);
    hide(phase::credit::history::paid);
    hide(generation::funded);
    hide(generation::suffix);
    hide(set_int_range);
    hide(generation::reached);
    hide(reuse::linked);
    hide(Visit::waiting);
    hide(phase::poll);
    hide(request);
    hide(Request::supported);
    let h = c.wait.history;
    assert(h.take(h.len() as int) =~= h);
    reuse::lemma_wait(g, c.wait, h.len() as int);
    operation::lemma_issue(g, a, q);
}

proof fn lemma_delivery(g: Projection, a: Fetch, q: Request, c: Cut)
    requires
        c.ready(g, a, q),
    ensures
        q.supported() && q.dtype == Storage::Bf16 && q.barrier == Some(g.initial.address),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        c.delivered(g, a, q),
        a.request(g) == Some(q) && generation::complete(g, c.wait.history),
        c.observed(g, a) && vacant(a, q, c.live),
{
    hide(Fetch::request);
    hide(Fetch::step);
    hide(Fetch::thread);
    hide(Fetch::ctx);
    hide(Cut::observed);
    hide(generation::complete);
    hide(vacant);
    hide(stable);
    hide(permitted);
    hide(record);
    hide(operation::interval);
    hide(release::preserved);
    hide(input_valid);
    hide(initialized);
    hide(Images::bounded);
    hide(Request::supported);
    hide(readable_buffer);
    hide(service);
    hide(after);
    hide(frame);
    hide(cell);
    release::lemma_release(
        g,
        a,
        q,
        c.wait.history,
        c.prior,
        c.before,
        c.events,
        c.images,
        c.old,
        epoch(a),
    );
}

proof fn lemma_footprint(q: Request, post: Images, k: nat)
    ensures
        ({
            let e = record(q, post, k);
            &&& e.generation == k && e.reads == Set::<int>::empty() && e.writes.dom() == keys(q)
        }),
{
    hide(keys);
    hide(physical);
    hide(Storage::decode);
}

/// The phase starts at zero even when the issuer has already crossed CTA
/// barriers. Full payment closes it unobserved; only the actual poll links
/// it to the observed successor. The current CTA image is still unchanged.
pub proof fn lemma_publish(g: Projection, a: Fetch, q: Request, c: Cut)
    requires
        c.ready(g, a, q),
    ensures
        g.initial.generation == 0 && reuse::linked(g, c.wait, reuse::at(g, 1).initial),
        q.supported() && q.dtype == Storage::Bf16 && q.barrier == Some(g.initial.address),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        ({
            let z = c.live;
            let now = c.now();
            let post = after(q, now);
            let k = epoch(a);
            let e = record(q, post, k);
            let y = c.publish(g, a, q)->Some_0;
            &&& c.delivered(g, a, q) && c.publish(g, a, q) == Some(y)
            &&& !z.seen.dom().contains(key(a)) && y.seen.get(key(a)) == Some(e)
            &&& e.generation == k && e.reads == Set::<int>::empty() && e.writes.dom() == keys(q)
            &&& dispatch::coherent(y) && init_log::reserved(y.seen, g.initial.address)
            &&& shared_log::bits(y.seen, k) == shared_log::bits(z.seen, k)
            &&& shared_log::ideals(y.seen, k) == shared_log::ideals(z.seen, k)
        }),
{
    hide(Cut::delivered);
    hide(Cut::ready);
    hide(Cut::now);
    hide(Fetch::request);
    hide(Cut::observed);
    hide(reuse::linked);
    hide(reuse::at);
    hide(generation::complete);
    hide(vacant);
    hide(Request::supported);
    hide(Request::bytes);
    hide(after);
    hide(record);
    hide(keys);
    hide(epoch);
    hide(key);
    hide(dispatch::coherent);
    hide(init_log::reserved);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    lemma_delivery(g, a, q, c);
    lemma_observation(g, a, q, c);
    lemma_footprint(q, after(q, c.now()), epoch(a));
    lemma_insert(a, q, c.live, record(q, after(q, c.now()), epoch(a)));
}

} // verus!
