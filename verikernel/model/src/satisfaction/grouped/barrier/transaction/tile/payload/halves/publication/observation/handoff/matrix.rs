//! A non-transposed x4 load on the actual post-insertion dispatch suffix.
//! Address providers are sampled before issue, even when the load overwrites
//! its own address register. The observer need not be the data lane.
use super::*;
use crate::satisfaction::grouped::{
    self,
    realization::{self, origin, packet},
    work,
};
use crate::warp::matrix::{self as x4, values};
use verimath_model::analysis::Cut as RealCut;

mod controls;
mod issue;
pub mod panel;
pub mod progress;

verus! {

pub ghost struct Load {
    pub suffix: Seq<int>,
    pub trace: run::Trace,
    pub warp: int,
    pub next: Live,
    pub addr: Reg32,
    pub dst: [Reg32; 4],
}

impl Load {
    pub open spec fn rows(self) -> Seq<int> {
        x4::rows(self.trace.live.xs[self.warp].group.warp, self.addr)
    }

    pub open spec fn address(self, slot: origin::Slot) -> int {
        origin::address(self.trace.live.xs[self.warp], self.addr, false, slot)
    }

    /// No proposed event, released image or register contents. Reservation
    /// here covers only the suffix up to (but not including) this load.
    pub open spec fn issued(self, g: Projection, a: Fetch, z: Live) -> bool {
        let p = a.publication;
        let u = self.trace.live;
        let x = u.xs[self.warp];
        &&& run::steps(&g.launch, g.placement, p.cta, p.choices, run::empty(z), self.suffix)
            == Some(self.trace)
        &&& init_log::reserved(u.seen, g.initial.address)
        &&& 0 <= self.warp < u.xs.len() && x.visits.len() == epoch(a) + 1
        &&& barrier::at_work(p.cta, self.warp, x)
        &&& p.cta.lines[x.group.warp.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: self.addr, dst_r4: self.dst, trans: false },
        })
        &&& dispatch::apply(&g.launch, g.placement, p.cta, p.choices, u, self.warp) == Some(
            self.next,
        )
    }

    /// Individual rows may alias one another or extend outside the request,
    /// but none may alias the live mbarrier.
    pub open spec fn apart(self, object: int) -> bool {
        forall|p: int|
            0 <= p < 32 ==> {
                let b = #[trigger] self.rows()[p];
                b + 16 <= object || object + 8 <= b
            }
    }

    pub open spec fn routed(self, g: Projection, a: Fetch, z: Live, slot: origin::Slot) -> bool {
        let u = self.trace.live;
        let x = u.xs[self.warp];
        let id = (self.warp, x.group.round);
        let k = epoch(a) + 1;
        let b = self.address(slot);
        let (p, col) = x4::matrix_coord(false, slot.lane, slot.pos, slot.half);
        let bits = shared_log::bits(u.seen, k);
        let exact = shared_log::ideals(u.seen, k);
        &&& origin::valid(slot) && 0 <= p < 32 && 0 <= col < 8
        &&& spec_current_r(x.group.warp.threads[p], self.addr) == Ok(self.rows()[p])
        &&& b == self.rows()[p] + 2 * col && b % 2 == 0 && 0 <= b && b + 2 <= 4294967296
        &&& reader::reads(g, a, z, self.suffix, self.trace, self.warp, self.next, b)
        &&& self.next.xs[self.warp].group.round == x.group.round + 1
        &&& self.next.seen[id].reads == x4::footprint(self.rows())
        &&& self.next.seen[id].writes.dom() == Set::<int>::empty()
        &&& shared_log::clear(u.seen, k, self.next.seen[id].reads, self.next.seen[id].writes.dom())
        &&& bits.dom().contains(b) && exact.dom().contains(b)
        &&& origin::reaches(self.next, self.warp, slot, self.dst[slot.pos], (bits[b], exact[b]))
    }
}

/// One output position, including both the selected physical register half
/// and the ideal half at that same register ID in the successor view.
pub open spec fn received(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
    load: Load,
    slot: origin::Slot,
    index: int,
) -> bool {
    let u = load.trace.live;
    let x = u.xs[load.warp];
    let k = epoch(a);
    let b = load.address(slot);
    let c = bytes.cut(g, w, lane);
    let post = after(q, c.now());
    let e = u.seen[key(a)];
    let bits = shared_log::bits(u.seen, k + 1);
    let exact = shared_log::ideals(u.seen, k + 1);
    let p = position(q, index);
    &&& load.routed(g, a, bytes.inserted(g, a, q, w), slot)
    &&& barrier::released(a.publication.cta, u.xs, k as int, x.visits[k as int])
    &&& load.next.seen[(load.warp, x.group.round)].generation == k + 1
    &&& e == record(q, post, k)
    &&& shared_log::source(u.seen, k, b) != Some(key(a))
    &&& shared_log::source(u.seen, k + 1, b) == Some(key(a))
    &&& shared_log::latest(u.seen, k + 1, b, key(a))
    &&& 0 <= index < q.count() && shared(q, index) == b
    &&& cell(q, &g.inp, c.images[0], c.now(), post, e, index)
    &&& bits.get(b) == physical(post.shared).get(b) && exact.get(b) == ideals(c.old, e).get(b)
    &&& if inside(q.shape, p) {
        let word = old_bits(&g.inp, q.desc.map.buf_id as int, p);
        bits.get(b) == Some(word as u16) && exact.get(b) == Some(
            RealCut::point(Storage::Bf16.decode(word)),
        )
    } else {
        bits.get(b) == Some(0u16) && exact.get(b) == Some(RealCut::point(0real))
    }
}

pub proof fn lemma_half(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
    load: Load,
    slot: origin::Slot,
) -> (index: int)
    requires
        evidence(g, a, q, w, lane, bytes),
        load.issued(g, a, bytes.inserted(g, a, q, w)),
        load.apart(g.initial.address),
        origin::valid(slot),
        keys(q).contains(load.address(slot)),
    ensures
        published(g, a, q, w, lane, bytes),
        received(g, a, q, w, lane, bytes, load, slot, index),
        shared(q, index) == load.address(slot),
{
    hide(Load::issued);
    hide(Load::apart);
    hide(Load::address);
    hide(origin::reaches);
    hide(reader::reads);
    hide(published);
    hide(ByteHistory::inserted);
    hide(shared_log::clear);
    hide(shared_log::source);
    hide(shared_log::latest);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    hide(barrier::released);
    hide(keys);
    hide(record);
    hide(after);
    hide(cell);
    hide(Storage::decode);
    issue::lemma_reader(g, a, bytes.inserted(g, a, q, w), load, slot);
    super::lemma_read(
        g,
        a,
        q,
        w,
        lane,
        bytes,
        load.suffix,
        load.trace,
        load.warp,
        load.next,
        load.address(slot),
    )
}

} // verus!
