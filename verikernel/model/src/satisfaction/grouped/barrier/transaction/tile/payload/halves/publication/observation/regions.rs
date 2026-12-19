//! Sufficient byte ranges for a single load on this object. Replay still owes
//! both complete streams, including requests already pending at issue, in the
//! actual order. Image continuity is not evidence of that coverage.
use super::*;
use lifetime::Access as Event;

verus! {

pub open spec fn disjoint(g: Projection, q: Request, lo: int, hi: int) -> bool {
    &&& hi <= q.shared || q.shared + q.bytes() <= lo
    &&& hi <= g.initial.address || g.initial.address + 8 <= lo
}

/// A holed global box still occupies its entire shared span. Before issue
/// only the global input needs protection; shared accesses may overlap.
pub open spec fn allowed(g: Projection, q: Request, e: Event, issued: bool) -> bool {
    match e {
        Event::Global(m) => !m.is_write,
        Event::Shared { addr, bytes, .. } => !issued || disjoint(g, q, addr, addr + bytes.len()),
        Event::Pending(r) | Event::Service(r) => r.barrier is Some && (!issued || disjoint(
            g,
            q,
            r.shared,
            r.shared + r.bytes(),
        )),
    }
}

pub open spec fn regions(g: Projection, a: Fetch, q: Request, bytes: ByteHistory) -> bool {
    &&& lifetime::continuous(bytes.prior, bytes.before)
    &&& lifetime::continuous(bytes.events, bytes.images)
    &&& bytes.before[0].global == a.publication.cta.init.mem
    &&& bytes.before[bytes.prior.len() as int] == bytes.images[0]
    &&& bytes.images[0].global == a.thread().mem && bytes.images[0].bounded()
    &&& bytes.images[bytes.events.len() as int].bounded()
    &&& forall|i: int|
        0 <= i < bytes.prior.len() ==> allowed(g, q, #[trigger] bytes.prior[i], false)
    &&& forall|i: int|
        0 <= i < bytes.events.len() ==> allowed(g, q, #[trigger] bytes.events[i], true)
}

proof fn lemma_other(g: Projection, q: Request, x: Images, e: Event, y: Images, b: int)
    requires
        allowed(g, q, e, true),
        lifetime::frame(x, e, y),
    ensures
        !lifetime::claims(e, false, true, b),
        q.shared <= b < q.shared + q.bytes() || g.initial.address <= b < g.initial.address + 8
            ==> !lifetime::claims(e, true, true, b) && !lifetime::claims(e, true, false, b),
{
    hide(lifetime::ordinary_frame);
    hide(after);
    hide(Request::supported);
    hide(touched);
    match e {
        Event::Pending(r) | Event::Service(r) => {
            lemma_shared(r, b);
        },
        _ => {},
    }
}

pub proof fn lemma_protected(g: Projection, a: Fetch, q: Request, w: wait::Cut, bytes: ByteHistory)
    requires
        a.request(g) == Some(q),
        forall|j: int| 0 < j < w.history.len() ==> !(#[trigger] w.history[j] is Load),
        regions(g, a, q, bytes),
    ensures
        bytes.protected(g, a, q, w),
{
    hide(Fetch::request);
    hide(request);
    hide(Request::supported);
    hide(Images::bounded);
    hide(generation::reached);
    hide(phase::credit::outstanding);
    hide(placement::admissible);
    hide(spec_state_well_formed);
    hide(lifetime::frame);
    hide(touched);
    operation::lemma_issue(g, a, q);
    lemma_request(
        &g.op,
        &g.inp,
        &g.launch,
        g.binding,
        g.placement,
        g.lines,
        a.ctx(),
        a.thread(),
        q,
    );
    assert forall|i: int, b: int| 0 <= i < bytes.prior.len() implies !#[trigger] lifetime::claims(
        bytes.prior[i],
        false,
        true,
        b,
    ) by {
        assert(allowed(g, q, bytes.prior[i], false));
    }
    let events = bytes.events;
    let images = bytes.images;
    assert forall|i: int, dst: bool, b: int|
        0 <= i < events.len() implies !#[trigger] lifetime::conflict(q, events[i], dst, b) by {
        lemma_shared(q, b);
        lemma_other(g, q, images[i], events[i], images[i + 1], b);
    }
    assert forall|i: int, write: bool, b: int|
        0 <= i < events.len() && g.initial.address <= b < g.initial.address
            + 8 implies !#[trigger] lifetime::claims(events[i], true, write, b) by {
        lemma_other(g, q, images[i], events[i], images[i + 1], b);
    }
}

/// A live request crosses issue and is then serviced. Neither an empty
/// source footprint nor a gap between rows shrinks its shared destination.
proof fn pending_service(g: Projection, a: Fetch, q: Request, r: Request, x: Images)
    requires
        x.global == a.publication.cta.init.mem && x.global == a.thread().mem && x.bounded(),
        r.supported() && r.barrier is Some && 0 <= r.shared && r.shared + r.bytes() <= 4294967296,
        stable(r, x, x),
        disjoint(g, q, r.shared, r.shared + r.bytes()),
    ensures
        regions(
            g,
            a,
            q,
            ByteHistory {
                prior: seq![Event::Pending(r)],
                before: seq![x, x],
                events: seq![Event::Pending(r), Event::Service(r)],
                images: seq![x, x, after(r, x)],
                old: Map::empty(),
            },
        ),
{
    hide(Request::supported);
    hide(Images::bounded);
    hide(after);
    hide(stable);
    lemma_frame(r, x, x);
}

/// Crossing even one byte of either region excludes a reader as well as a
/// writer, but does not exclude an earlier use of the same shared storage.
proof fn crossing(g: Projection, q: Request, write: bool, addr: int, data: Seq<int>)
    requires
        q.bytes() > 0 && data.len() > 0,
        (addr < q.shared + q.bytes() && q.shared < addr + data.len()) || (addr < g.initial.address
            + 8 && g.initial.address < addr + data.len()),
    ensures
        allowed(g, q, Event::Shared { addr, write, bytes: data }, false),
        !allowed(g, q, Event::Shared { addr, write, bytes: data }, true),
{
}

} // verus!
