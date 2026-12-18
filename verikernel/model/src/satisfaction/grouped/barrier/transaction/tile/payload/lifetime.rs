//! Between one reached issue and its own service, in one CTA and the global
//! image. Replay must supply the actual dynamic occurrences in execution order:
//! include earlier requests still pending at issue, each subsequent issue and
//! service, and every intervening ordinary access. Do not omit duplicates,
//! same-value writes, other lanes, or accesses from the issuing lane. A global
//! event's step index is local to its thread, not an ordering across threads.
//!
//! `continuous` checks the image chain, not completeness or provenance. Replay
//! must justify the projection for every admissible order, including coverage of
//! competing attempts before relying on successful reads. A shared interval is
//! a projection of actual CTA bytes, not a relabelled global event. A service
//! frame records its net payload effect; it grants neither service authority
//! nor atomic visibility. Publication, progress and later reuse are separate.
use super::*;

mod controls;

verus! {

pub ghost enum Access {
    Global(MemoryEvent),
    Shared { addr: int, write: bool, bytes: Seq<int> },
    Pending(Request),
    Service(Request),
}

/// A pending request already claims its destination, even though it has not
/// updated the image. Both DMA directions use the exact, possibly holed box.
pub open spec fn claims(e: Access, smem: bool, write: bool, a: int) -> bool {
    match e {
        Access::Global(m) => !smem && m.is_write == write && m.addr <= a < m.addr + m.width,
        Access::Shared { addr, write: w, bytes } => smem && w == write && addr <= a < addr
            + bytes.len(),
        Access::Pending(r) | Access::Service(r) => smem == (write == (r.barrier is Some))
            && touched(r, write).contains(a),
    }
}

/// `dst` selects the protected side of q, not the direction of the other
/// access. Source readers may share; a destination excludes even a reader.
pub open spec fn conflict(q: Request, e: Access, dst: bool, a: int) -> bool {
    let smem = dst == (q.barrier is Some);
    &&& touched(q, dst).contains(a)
    &&& claims(e, smem, true, a) || (dst && claims(e, smem, false, a))
}

pub open spec fn clear(q: Request, events: Seq<Access>) -> bool {
    forall|i: int, dst: bool, a: int|
        0 <= i < events.len() ==> !#[trigger] conflict(q, events[i], dst, a)
}

/// Recover an actual occurrence, side, byte and box cell, independently of
/// the values at either endpoint and even if the proposed image chain fails.
pub proof fn lemma_conflict(q: Request, events: Seq<Access>) -> (w: (int, bool, int, int))
    requires
        q.supported(),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        !clear(q, events),
    ensures
        ({
            let (i, dst, a, cell) = w;
            &&& 0 <= i < events.len() && conflict(q, events[i], dst, a)
            &&& cell == index(q, dst, a) && hits(q, dst, cell, a)
        }),
{
    let (i, dst, a) = choose|i: int, dst: bool, a: int|
        0 <= i < events.len() && #[trigger] conflict(q, events[i], dst, a);
    let cell = lemma_access(q, dst, a);
    (i, dst, a, cell)
}

/// The intersection need not contain either access in full. Use mathematical
/// endpoints, including for a last byte at 2^64 - 1.
pub proof fn lemma_global_overlap(q: Request, i: int, b: int, m: MemoryEvent) -> (a: int)
    requires
        q.supported(),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        0 <= i < q.count(),
        global(q, i) == Some(b),
        q.barrier is None || m.is_write,
        m.width > 0 && m.addr < b + q.width() && b < m.addr + m.width,
    ensures
        b <= a < b + q.width() && m.addr <= a < m.addr + m.width,
        conflict(q, Access::Global(m), q.barrier is None, a),
{
    let a = if b < m.addr {
        m.addr
    } else {
        b
    };
    lemma_hit(q, q.barrier is None, i, a);
    a
}

/// Only the image effect is needed here. Read provenance and legality remain
/// obligations of the step producing the access. No default value for holes.
pub open spec fn ordinary_frame(
    before: Map<int, int>,
    after: Map<int, int>,
    addr: int,
    write: bool,
    bytes: Seq<int>,
) -> bool {
    forall|a: int| #[trigger]
        after.get(a) == if write && addr <= a < addr + bytes.len() {
            Some(bytes[a - addr])
        } else {
            before.get(a)
        }
}

pub open spec fn frame(before: Images, e: Access, next: Images) -> bool {
    match e {
        Access::Global(m) => {
            &&& m.width == m.bytes.len() && m.width > 0
            &&& 0 <= m.addr && m.addr + m.width <= 18446744073709551616
            &&& next.shared == before.shared
            &&& ordinary_frame(before.global, next.global, m.addr, m.is_write, m.bytes)
        },
        Access::Shared { addr, write, bytes } => {
            &&& bytes.len() > 0 && 0 <= addr && addr + bytes.len() <= 4294967296
            &&& next.global == before.global
            &&& ordinary_frame(before.shared, next.shared, addr, write, bytes)
        },
        Access::Pending(r) | Access::Service(r) => {
            &&& r.supported() && 0 <= r.shared && r.shared + r.bytes() <= 4294967296
            &&& next == if e is Pending {
                before
            } else {
                after(r, before)
            }
        },
    }
}

/// A concrete ordinary step supplies the global event and its exact frame.
pub proof fn lemma_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    k: nat,
    m: MemoryEvent,
    smem: Map<int, int>,
)
    requires
        spec_step_mem_event(lines, ctx, s, k) == Some(m),
    ensures
        frame(
            Images { global: s.mem, shared: smem },
            Access::Global(m),
            Images { global: spec_next_state(lines, ctx, s).mem, shared: smem },
        ),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_step_mem_event_fields(lines, ctx, s, k, m);
    let mem = spec_next_state(lines, ctx, s).mem;
    assert forall|a: int| #[trigger]
        mem.get(a) == if m.is_write && m.addr <= a < m.addr + m.bytes.len() {
            Some(m.bytes[a - m.addr])
        } else {
            s.mem.get(a)
        } by {
        lemma_step_byte(lines, ctx, s, k, a);
    }
}

/// Image 0 is at issue; image n is just before service. Each occurrence
/// consumes the previous result, even when it is not itself a writer.
pub open spec fn continuous(events: Seq<Access>, images: Seq<Images>) -> bool {
    &&& images.len() == events.len() + 1
    &&& forall|i: int|
        0 <= i < events.len() ==> frame(images[i], #[trigger] events[i], images[i + 1])
}

pub open spec fn memory(x: Images, smem: bool) -> Map<int, int> {
    if smem {
        x.shared
    } else {
        x.global
    }
}

proof fn lemma_spared(x: Images, e: Access, y: Images, smem: bool, a: int)
    requires
        frame(x, e, y),
        !claims(e, smem, true, a),
    ensures
        byte_unchanged(memory(x, smem), memory(y, smem), a),
{
    match e {
        Access::Global(_) => {
            assert(y.global.get(a) == x.global.get(a) || smem);
        },
        Access::Shared { .. } => {
            assert(y.shared.get(a) == x.shared.get(a) || !smem);
        },
        Access::Pending(_) => {},
        Access::Service(r) => {
            if smem == (r.barrier is Some) {
                assert(!writes(r, x).dom().contains(a));
            }
        },
    }
}

/// Frame any byte at any cut, including absent keys in either address space.
pub proof fn lemma_untouched(events: Seq<Access>, images: Seq<Images>, k: int, smem: bool, a: int)
    requires
        continuous(events, images),
        0 <= k <= events.len(),
        forall|j: int| 0 <= j < k ==> !#[trigger] claims(events[j], smem, true, a),
    ensures
        byte_unchanged(memory(images[0], smem), memory(images[k], smem), a),
    decreases k,
{
    hide(frame);
    hide(claims);
    if k > 0 {
        lemma_untouched(events, images, k - 1, smem, a);
        lemma_spared(images[k - 1], events[k - 1], images[k], smem, a);
    }
}

/// Stability follows at every intermediate cut, not just at matching
/// endpoints. The destination need not have been initialized at issue.
pub proof fn lemma_stable(q: Request, events: Seq<Access>, images: Seq<Images>, k: int)
    requires
        continuous(events, images),
        clear(q, events),
        0 <= k <= events.len(),
        touched(q, false).subset_of(images[0].source(q).dom()),
    ensures
        stable(q, images[0], images[k]),
        forall|a: int| #[trigger]
            touched(q, true).contains(a) ==> byte_unchanged(
                images[0].destination(q),
                images[k].destination(q),
                a,
            ),
{
    hide(claims);
    hide(touched);
    assert forall|dst: bool, a: int| #[trigger] touched(q, dst).contains(a) implies {
        let smem = dst == (q.barrier is Some);
        byte_unchanged(memory(images[0], smem), memory(images[k], smem), a)
    } by {
        let smem = dst == (q.barrier is Some);
        assert forall|j: int| 0 <= j < k implies !#[trigger] claims(events[j], smem, true, a) by {
            assert(!conflict(q, events[j], dst, a));
        }
        lemma_untouched(events, images, k, smem, a);
    }
}

/// Feed the derived read snapshot into the existing service of this very
/// fetch. Its resulting frame can in turn appear in another live interval.
pub proof fn lemma_fetched_service(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    smem: Map<int, int>,
    q: Request,
    events: Seq<Access>,
    images: Seq<Images>,
    now: Images,
)
    requires
        request(op, inp, l, b, p, lines, ctx, s) == Some(q),
        permitted(op, q),
        continuous(events, images),
        images[0] == (Images { global: s.mem, shared: smem }),
        images[events.len() as int] == now,
        images[0].bounded() && now.bounded(),
        touched(q, false).subset_of(images[0].source(q).dom()),
        clear(q, events),
    ensures
        q.supported() && 0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        stable(q, Images { global: s.mem, shared: smem }, now),
        ({
            let post = after(q, now);
            &&& service(op, inp, l, b, p, lines, ctx, s, smem, now) == Some((q, post))
            &&& frame(now, Access::Service(q), post) && post.bounded()
            &&& post.source(q) == now.source(q)
            &&& writes(q, now).dom() == touched(q, true)
            &&& post.destination(q).dom() == now.destination(q).dom().union(touched(q, true))
            &&& forall|a: int|
                !touched(q, true).contains(a) ==> #[trigger] byte_unchanged(
                    now.destination(q),
                    post.destination(q),
                    a,
                )
        }),
{
    hide(request);
    hide(permitted);
    hide(stable);
    hide(after);
    hide(service);
    lemma_stable(q, events, images, events.len() as int);
    lemma_service(op, inp, l, b, p, lines, ctx, s, smem, now);
    lemma_frame(q, images[0], now);
}

} // verus!
