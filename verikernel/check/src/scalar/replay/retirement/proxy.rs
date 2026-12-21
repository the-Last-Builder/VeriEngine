//! One register stream per physical warp. Feed every executed instruction
//! once; project the returned attempt onto *each* resolved row it touches.
//! Close only touched rows at the matching CTA release. Stop on any error:
//! neither a skipped attempt nor a failed transition authorizes a prefix.
//! The caller owes the actual histories, full footprints, same CTA, barrier
//! participation, and alignment of warpgroup issues/commits/waits.
use super::{RegisterError, RegisterStream, Ticket};
use crate::model_proofs::warp_retirement::proxy::*;
use verikernel_model::ir::KernelInst;
use verikernel_model::warp::retirement::{proxy::*, *};
use vstd::prelude::*;

pub mod streams;
pub mod table;

verus! {

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Error {
    Register(RegisterError),
    Position,
    Conflict,
    MissingWriter,
    MissingProxy,
    Pending,
}

/// Only a successful dynamic instruction step can produce an attempt.
/// The ticket, if present, came from that step's register clock.
#[derive(Debug, Eq, PartialEq)]
pub struct Attempt {
    site: Site,
    store: bool,
    ticket: Option<Ticket>,
}

impl Attempt {
    pub closed spec fn id(&self) -> Site {
        self.site
    }

    pub closed spec fn describes(&self, h: History) -> bool {
        let s = self.site;
        let inst = h.ops[s.index as int];
        &&& at(h, s)
        &&& self.store == (inst is StMatrixX4B16)
        &&& self.ticket is None && !self.store ==> inst is LdMatrixX4B16
        &&& self.ticket is Some <==> issue(inst)
        &&& self.ticket is Some ==> self.ticket->Some_0.labels(
            h.ops.take(s.index + 1),
            s.index as int,
        )
        &&& self.ticket is Some ==> self.ticket->Some_0.labels(h.ops, s.index as int)
    }

    pub fn site(&self) -> (s: Site)
        ensures
            s == self.id(),
    {
        self.site
    }

    pub fn ticket(&self) -> (t: Option<Ticket>)
        ensures
            forall|h: History| #[trigger]
                self.describes(h) ==> {
                    let s = self.id();
                    &&& (t is Some <==> issue(h.ops[s.index as int]))
                    &&& t is Some ==> t->Some_0.labels(h.ops.take(s.index + 1), s.index as int)
                },
    {
        self.ticket
    }
}

pub struct Stream {
    registers: RegisterStream,
    warp: usize,
    count: usize,
    generation: usize,
    round: usize,
    proxy: Option<Site>,
    barrier: Option<Site>,
}

impl Stream {
    pub closed spec fn represents(&self, h: History) -> bool {
        &&& self.count <= h.ops.len()
        &&& self.registers.represents(h.ops.take(self.count as int))
        &&& self.proxy is Some ==> {
            let f = self.proxy->Some_0;
            &&& at(h, f) && h.ops[f.index as int] is FenceProxyAsyncSharedCta
            &&& f.warp == self.warp && f.index < self.count && f.round <= self.round
        }
        &&& self.barrier is Some ==> {
            let b = self.barrier->Some_0;
            &&& arrival(h, b) && b.warp == self.warp && b.generation + 1 == self.generation
            &&& b.index + 1 == self.count && b.round == self.round
        }
    }

    pub fn empty(warp: usize) -> (stream: Self)
        ensures
            stream.position() == (warp, 0usize, 0usize),
            forall|h: History| #[trigger] stream.represents(h),
    {
        let stream = Stream {
            registers: RegisterStream::empty(),
            warp,
            count: 0,
            generation: 0,
            round: 0,
            proxy: None,
            barrier: None,
        };
        assert forall|h: History| #[trigger] stream.represents(h) by {
            assert(h.ops.take(0) =~= Seq::<KernelInst>::empty());
        }
        stream
    }

    pub fn registers(&self) -> (r: &RegisterStream)
        ensures
            forall|h: History| #[trigger]
                self.represents(h) ==> r.represents(h.ops.take(self.position().1 as int)),
    {
        &self.registers
    }

    pub closed spec fn position(&self) -> (usize, usize, usize) {
        (self.warp, self.count, self.generation)
    }

    pub open spec fn next(&self, round: usize, pc: usize) -> Site {
        let (warp, index, generation) = self.position();
        Site { warp, index, generation, round, pc }
    }

    pub fn advance(&mut self, round: usize, pc: usize, inst: &KernelInst) -> (out: Result<
        Option<Attempt>,
        Error,
    >)
        ensures
            out is Err ==> *final(self) == *old(self),
            out is Ok ==> {
                let s = old(self).next(round, pc);
                let a = out->Ok_0;
                &&& (a is Some <==> *inst is StMatrixX4B16 || *inst is LdMatrixX4B16 || issue(
                    *inst,
                ))
                &&& a is Some ==> a->Some_0.id() == s
                &&& final(self).position().0 == s.warp
                &&& final(self).position().1 == s.index + 1
                &&& final(self).position().2 == s.generation + if *inst is BarSync {
                    1int
                } else {
                    0int
                }
                &&& forall|h: History| #[trigger]
                    old(self).represents(h) && at(h, s) && h.ops[s.index as int] == *inst ==> {
                        &&& final(self).represents(h)
                        &&& register_order(h.ops.take(s.index + 1))
                        &&& a is Some ==> a->Some_0.describes(h)
                    }
            },
    {
        if self.warp >= 32 || self.count == usize::MAX || (self.count != 0 && self.round >= round)
            || (matches!(inst, KernelInst::BarSync) && self.generation == usize::MAX) {
            return Err(Error::Position);
        }
        let s = Site { warp: self.warp, round, pc, generation: self.generation, index: self.count };
        let label = match self.registers.advance(inst) {
            Err(e) => return Err(Error::Register(e)),
            Ok(label) => label,
        };
        self.count += 1;
        self.round = round;
        self.barrier = None;
        if matches!(inst, KernelInst::BarSync) {
            self.barrier = Some(s);
            self.generation += 1;
        } else if matches!(inst, KernelInst::FenceProxyAsyncSharedCta) {
            self.proxy = Some(s);
        }
        let store = matches!(inst, KernelInst::StMatrixX4B16 { .. });
        let a = if store || label.is_some() || matches!(inst, KernelInst::LdMatrixX4B16 { .. }) {
            Some(Attempt { site: s, store, ticket: label })
        } else {
            None
        };
        proof {
            assert forall|h: History| #[trigger]
                old(self).represents(h) && at(h, s) && h.ops[s.index as int] == *inst implies {
                &&& self.represents(h)
                &&& register_order(h.ops.take(s.index + 1))
                &&& a is Some ==> a->Some_0.describes(h)
            } by {
                let prior = h.ops.take(s.index as int);
                assert(old(self).registers.represents(prior));
                assert(h.ops.take(s.index + 1) =~= prior.push(*inst));
                assert(prior.push(*inst).take(s.index as int) =~= prior);
            }
        }
        Ok(a)
    }
}

/// A borrow of all declared warp streams at a common barrier. Neither a PC
/// alone nor a caller's assertion of completion can advance a row.
pub struct Release<'a> {
    streams: &'a [Stream],
    generation: usize,
    pc: usize,
}

pub open spec fn represented(streams: &[Stream], hs: Seq<History>) -> bool {
    &&& streams.len() == hs.len()
    &&& forall|g: int| 0 <= g < hs.len() ==> #[trigger] streams@[g].represents(hs[g])
}

impl<'a> Release<'a> {
    pub closed spec fn represents(&self, hs: Seq<History>) -> bool {
        &&& represented(self.streams, hs)
        &&& self.ready(hs.len() as int)
        &&& rendezvous(hs, self.generation, self.pc)
    }

    spec fn ready(&self, n: int) -> bool {
        forall|g: int|
            0 <= g < n ==> {
                let s = #[trigger] self.streams@[g];
                &&& s.warp == g && s.barrier is Some
                &&& s.barrier->Some_0.generation == self.generation && s.barrier->Some_0.pc
                    == self.pc
            }
    }

    proof fn lemma_arrived(&self, hs: Seq<History>)
        requires
            1 <= self.streams.len() <= 32,
            self.ready(self.streams.len() as int),
            represented(self.streams, hs),
        ensures
            rendezvous(hs, self.generation, self.pc),
    {
        assert forall|g: int| 0 <= g < hs.len() implies joined(
            #[trigger] hs[g],
            g,
            self.generation,
            self.pc,
        ) by {
            let s = self.streams@[g];
            assert(s.represents(hs[g]));
            assert(arrival(hs[g], s.barrier->Some_0));
        }
    }

    pub fn check(streams: &'a [Stream], generation: usize, pc: usize) -> (r: Option<Self>)
        ensures
            r is Some ==> {
                let cut = r->Some_0;
                &&& 1 <= streams.len() <= 32
                &&& forall|hs: Seq<History>| #[trigger]
                    represented(streams, hs) ==> cut.represents(hs) && rendezvous(
                        hs,
                        generation,
                        pc,
                    )
            },
    {
        if streams.is_empty() || streams.len() > 32 {
            return None;
        }
        let cut = Release { streams, generation, pc };
        let mut i = 0;
        while i < streams.len()
            invariant
                i <= streams.len(),
                cut.ready(i as int),
                cut.streams == streams,
                cut.generation == generation,
                cut.pc == pc,
            decreases streams.len() - i,
        {
            let s = &streams[i];
            let Some(b) = s.barrier else { return None };
            if s.warp != i || b.pc != cut.pc || b.generation != cut.generation {
                return None;
            }
            i += 1;
        }
        proof {
            assert forall|hs: Seq<History>| #[trigger] represented(streams, hs) implies rendezvous(
                hs,
                generation,
                pc,
            ) by {
                cut.lemma_arrived(hs);
            }
        }
        Some(cut)
    }
}

#[derive(Copy, Clone)]
struct Pending {
    site: Site,
    label: Ticket,
}

spec fn slot(q: Seq<Option<Pending>>, g: usize) -> Option<Pending> {
    if g < q.len() {
        q[g as int]
    } else {
        None
    }
}

spec fn holds(q: Seq<Option<Pending>>, hs: Seq<History>, s: Site) -> bool {
    let t = slot(q, s.warp);
    &&& t is Some
    &&& t->Some_0.site.generation == s.generation
    &&& t->Some_0.label.labels(hs[s.warp as int].ops, t->Some_0.site.index as int)
    &&& s.round <= t->Some_0.site.round && s.index <= t->Some_0.site.index
    &&& ticket(hs[s.warp as int].ops, s.index as int) <= t->Some_0.label.number()
}

/// Sparse up to the greatest reader ordinal, bounded by the CTA width.
/// A later issue on one stream subsumes older tickets on that stream only.
fn retain(q: &mut Vec<Option<Pending>>, p: Pending) -> (ok: bool)
    ensures
        !ok ==> *final(q) == *old(q),
        ok ==> slot(final(q)@, p.site.warp) == Some(p),
        ok ==> forall|hs: Seq<History>, s: Site| #[trigger]
            holds(old(q)@, hs, s) && p.site.warp < hs.len() && p.label.labels(
                hs[p.site.warp as int].ops,
                p.site.index as int,
            ) ==> holds(final(q)@, hs, s),
{
    let g = p.site.warp;
    if g >= 32 {
        return false;
    }
    if g < q.len() {
        if let Some(t) = q[g] {
            if t.site.generation != p.site.generation || t.site.round > p.site.round || t.site.index
                > p.site.index || t.label.group > p.label.group {
                return false;
            }
        }
    }
    while q.len() <= g
        invariant
            g < 32,
            forall|w: usize| #[trigger] slot(q@, w) == slot(old(q)@, w),
        decreases 32 - q.len(),
    {
        let ghost before = q@;
        q.push(None);
        assert forall|w: usize| #[trigger] slot(q@, w) == slot(old(q)@, w) by {
            assert(slot(before, w) == slot(old(q)@, w));
        }
    }
    let ghost before = q@;
    q.set(g, Some(p));
    proof {
        assert forall|hs: Seq<History>, s: Site| #[trigger]
            holds(old(q)@, hs, s) && p.site.warp < hs.len() && p.label.labels(
                hs[p.site.warp as int].ops,
                p.site.index as int,
            ) implies holds(q@, hs, s) by {
            if s.warp != g {
                assert(slot(before, s.warp) == slot(old(q)@, s.warp));
            }
        }
    }
    true
}

pub struct Row {
    writer: Option<Site>,
    visible: bool,
    generation: usize,
    open: bool,
    pending: Vec<Option<Pending>>,
}

impl Row {
    pub closed spec fn is_open(&self) -> bool {
        self.open
    }

    pub closed spec fn represents(&self, hs: Seq<History>, a: u32, past: Seq<Site>) -> bool {
        &&& safe(hs, a, past)
        &&& self.writer is Some ==> latest(hs, past, self.writer->Some_0)
        &&& self.visible ==> self.writer is Some && published(hs, self.writer->Some_0)
        &&& forall|j: int|
            0 <= j < past.len() ==> {
                let s = #[trigger] past[j];
                &&& s.generation < self.generation || (self.open && s.generation == self.generation)
                &&& writes(hs, s) ==> self.writer is Some && s.generation
                    <= self.writer->Some_0.generation
                &&& issue(op(hs, s)) ==> finished(hs, s) || (self.open && s.generation
                    == self.generation && holds(self.pending@, hs, s))
            }
    }

    pub fn empty() -> (row: Row)
        ensures
            forall|hs: Seq<History>, a: u32|
                a % 16 == 0 ==> #[trigger] row.represents(hs, a, Seq::empty()),
    {
        Row { writer: None, visible: false, generation: 0, open: false, pending: Vec::new() }
    }

    /// Return the physical writer to use for the read (the new writer on a
    /// store). Count attempts independently of whether data replay succeeds.
    pub fn attempt(&mut self, event: &Attempt) -> (out: Result<Site, Error>)
        ensures
            out is Err ==> *final(self) == *old(self),
            out is Ok ==> final(self).is_open(),
            out is Ok ==> forall|hs: Seq<History>, a: u32, past: Seq<Site>| #[trigger]
                old(self).represents(hs, a, past) && attempted(hs, a, event.id())
                    && event.describes(hs[event.id().warp as int]) ==> {
                    let p = past.push(event.id());
                    &&& final(self).represents(hs, a, p) && safe(hs, a, p)
                    &&& if writes(hs, event.id()) {
                        out->Ok_0 == event.id()
                    } else {
                        source(hs, past, event.id(), out->Ok_0)
                    }
                },
    {
        let s = event.site;
        if s.generation < self.generation || (self.open && s.generation != self.generation) {
            return Err(Error::Position);
        }
        let writer = if event.store {
            if self.open {
                return Err(Error::Conflict);
            }
            self.writer = Some(s);
            self.visible = false;
            s
        } else {
            let Some(w) = self.writer else { return Err(Error::MissingWriter) };
            if w.generation >= s.generation {
                return Err(Error::Conflict);
            }
            if let Some(label) = event.ticket {
                if !self.visible {
                    return Err(Error::MissingProxy);
                }
                if !retain(&mut self.pending, Pending { site: s, label }) {
                    return Err(Error::Position);
                }
            }
            w
        };
        self.open = true;
        self.generation = s.generation;
        proof {
            assert forall|hs: Seq<History>, a: u32, past: Seq<Site>| #[trigger]
                old(self).represents(hs, a, past) && attempted(hs, a, s) && event.describes(
                    hs[s.warp as int],
                ) implies {
                let p = past.push(s);
                &&& self.represents(hs, a, p) && safe(hs, a, p)
                &&& if writes(hs, s) {
                    writer == s
                } else {
                    source(hs, past, s, writer)
                }
            } by {
                if !event.store {
                    assert(source(hs, past, s, writer));
                }
                assert(ordered(hs, past, s));
                lemma_append(hs, a, past, s, writer);
                if issue(op(hs, s)) {
                    assert(holds(self.pending@, hs, s));
                }
                let next = past.push(s);
                assert forall|j: int| 0 <= j < next.len() implies {
                    let t = #[trigger] next[j];
                    &&& t.generation < s.generation || t.generation == s.generation
                    &&& writes(hs, t) ==> t.generation <= writer.generation
                    &&& issue(op(hs, t)) ==> finished(hs, t) || (t.generation == s.generation
                        && holds(self.pending@, hs, t))
                } by {
                    if j < past.len() {
                        assert(next[j] == past[j]);
                    }
                }
            }
        }
        Ok(writer)
    }

    fn drained(&self, cut: &Release) -> (ok: bool)
        ensures
            ok ==> forall|hs: Seq<History>, s: Site| #[trigger]
                holds(self.pending@, hs, s) && represented(cut.streams, hs) && cut.ready(
                    hs.len() as int,
                ) && rendezvous(hs, cut.generation, cut.pc) && issue(op(hs, s)) ==> finished(hs, s),
    {
        let mut i = 0;
        while i < self.pending.len()
            invariant
                i <= self.pending.len(),
                forall|hs: Seq<History>, s: Site| #[trigger]
                    holds(self.pending@, hs, s) && s.warp < i && represented(cut.streams, hs)
                        && cut.ready(hs.len() as int) && rendezvous(hs, cut.generation, cut.pc)
                        && issue(op(hs, s)) ==> finished(hs, s),
            decreases self.pending.len() - i,
        {
            if let Some(p) = self.pending[i] {
                if i >= cut.streams.len() {
                    return false;
                }
                let stream = &cut.streams[i];
                let Some(b) = stream.barrier else { return false };
                let clock = stream.registers.clock();
                if p.site.generation != b.generation || p.site.round >= b.round || p.site.index
                    >= b.index || !clock.complete(p.label) {
                    return false;
                }
                proof {
                    assert forall|hs: Seq<History>, s: Site| #[trigger]
                        holds(self.pending@, hs, s) && s.warp == i && represented(cut.streams, hs)
                            && cut.ready(hs.len() as int) && rendezvous(hs, cut.generation, cut.pc)
                            && issue(op(hs, s)) implies finished(hs, s) by {
                        let h = hs[i as int];
                        assert(stream.represents(h));
                        let ops = h.ops.take(b.index + 1);
                        assert(clock.represents(ops));
                        assert(ops.take(p.site.index as int) =~= h.ops.take(p.site.index as int));
                        assert(p.label.labels(ops, p.site.index as int));
                        assert(guaranteed(ops, p.site.index as int));
                        assert(p.label.number() <= clock.released);
                        assert(issued(ops, s.index as int));
                        assert(ops.take(s.index as int) =~= h.ops.take(s.index as int));
                        assert(guaranteed(ops, s.index as int));
                        assert(arrival(h, b));
                    }
                }
            }
            i += 1;
        }
        true
    }

    /// Publish only a post-store proxy fence on the issuing warp. Require
    /// covering waits for every reader before letting any next epoch start.
    pub fn close(&mut self, cut: &Release) -> (out: Result<(), Error>)
        ensures
            out is Err ==> *final(self) == *old(self),
            out is Ok ==> !final(self).is_open(),
            out is Ok ==> forall|hs: Seq<History>, a: u32, past: Seq<Site>| #[trigger]
                old(self).represents(hs, a, past) && cut.represents(hs) ==> {
                    &&& final(self).represents(hs, a, past)
                    &&& forall|j: int|
                        0 <= j < past.len() && issue(op(hs, #[trigger] past[j])) ==> finished(
                            hs,
                            past[j],
                        )
                },
    {
        if !self.open || cut.generation != self.generation || self.generation == usize::MAX {
            return Err(Error::Position);
        }
        if !self.drained(cut) {
            return Err(Error::Pending);
        }
        if let Some(w) = self.writer {
            if w.generation == self.generation {
                if w.warp >= cut.streams.len() {
                    return Err(Error::Position);
                }
                let stream = &cut.streams[w.warp];
                let Some(b) = stream.barrier else { return Err(Error::Position) };
                if let Some(f) = stream.proxy {
                    if f.generation == w.generation && w.index < f.index && f.index < b.index
                        && w.round < f.round && f.round < b.round {
                        proof {
                            assert forall|hs: Seq<History>| #[trigger]
                                represented(cut.streams, hs) && cut.ready(hs.len() as int)
                                    && rendezvous(hs, cut.generation, cut.pc) implies published(
                                hs,
                                w,
                            ) by {
                                let h = hs[w.warp as int];
                                assert(stream.represents(h));
                                assert(at(h, f) && arrival(h, b));
                            }
                        }
                        self.visible = true;
                    }
                }
            }
        }
        self.open = false;
        self.generation += 1;
        self.pending.clear();
        Ok(())
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::{KernelInst::*, Reg32, Reg64, RegF32};

    fn store() -> KernelInst {
        StMatrixX4B16 {
            addr_r: Reg32 { id: 4 },
            vals_r4: [0, 1, 2, 3].map(|id| Reg32 { id }),
            trans: false,
        }
    }

    fn load() -> KernelInst {
        LdMatrixX4B16 {
            addr_r: Reg32 { id: 4 },
            dst_r4: [0, 1, 2, 3].map(|id| Reg32 { id }),
            trans: false,
        }
    }

    fn ss() -> KernelInst {
        WgmmaMmaAsyncSsBf16 {
            d_regs: (0..4).map(|id| RegF32 { id }).collect::<Vec<_>>().into(),
            desc_a: Reg64 { id: 0 },
            desc_b: Reg64 { id: 1 },
            n_dim: 8,
            scale_d: false,
            trans_a: false,
            trans_b: false,
        }
    }

    fn step(s: &mut Stream, op: KernelInst) -> Option<Attempt> {
        s.advance(2 * s.count, 7, &op).unwrap()
    }

    fn touch(s: &mut Stream, op: KernelInst, r: &mut Row) -> Result<Site, Error> {
        r.attempt(&step(s, op).unwrap())
    }

    fn cut(ss: &mut [Stream], generation: usize) -> Release<'_> {
        for s in &mut *ss {
            step(s, BarSync);
        }
        Release::check(ss, generation, 7).unwrap()
    }

    fn warps() -> [Stream; 8] {
        std::array::from_fn(Stream::empty)
    }

    fn initialized() -> ([Stream; 8], Row, Site) {
        let mut streams = warps();
        let mut row = Row::empty();
        let w = touch(&mut streams[4], store(), &mut row).unwrap();
        step(&mut streams[4], FenceProxyAsyncSharedCta);
        row.close(&cut(&mut streams, 0)).unwrap();
        (streams, row, w)
    }

    #[test]
    fn two_slots_keep_their_dynamic_writers_through_fill_reuse_and_drain() {
        let mut streams = warps();
        let mut slots = [Row::empty(), Row::empty()];
        let mut previous = None;
        for k in 0..=8 {
            let mut produced = None;
            if k < 8 {
                let w = touch(&mut streams[4], store(), &mut slots[k % 2]).unwrap();
                assert_eq!((w.warp, w.generation), (4, k));
                step(&mut streams[4], FenceProxyAsyncSharedCta);
                produced = Some(w);
            }
            if let Some(prior) = previous {
                for s in &mut streams[..4] {
                    step(s, WgmmaFence);
                    assert_eq!(touch(s, ss(), &mut slots[(k - 1) % 2]), Ok(prior));
                    step(s, WgmmaCommitGroup);
                    step(s, WgmmaWaitGroup { max_pending: 0 });
                }
            }
            let release = cut(&mut streams, k);
            if k < 8 {
                slots[k % 2].close(&release).unwrap();
            }
            if k > 0 {
                slots[(k - 1) % 2].close(&release).unwrap();
            }
            previous = produced;
        }
    }

    #[test]
    fn only_the_producers_later_proxy_before_release_publishes() {
        for misplaced in [
            WgmmaFence,
            WgmmaCommitGroup,
            BarSync,
            FenceProxyAsyncSharedCta,
        ] {
            let (mut streams, mut row, older) = initialized();
            step(&mut streams[4], FenceProxyAsyncSharedCta);
            let latest = touch(&mut streams[4], store(), &mut row).unwrap();
            assert_ne!(latest, older);
            match misplaced {
                BarSync => {}
                FenceProxyAsyncSharedCta => {
                    step(&mut streams[5], misplaced);
                }
                _ => {
                    step(&mut streams[4], misplaced);
                }
            }
            row.close(&cut(&mut streams, 1)).unwrap();
            step(&mut streams[4], FenceProxyAsyncSharedCta);
            assert_eq!(touch(&mut streams[1], load(), &mut row), Ok(latest));
            step(&mut streams[0], WgmmaFence);
            assert_eq!(
                touch(&mut streams[0], ss(), &mut row),
                Err(Error::MissingProxy)
            );
        }
    }

    #[test]
    fn attempts_conflict_in_both_orders_and_across_warps() {
        let mut s = warps();
        let mut row = Row::empty();
        assert_eq!(
            touch(&mut s[0], load(), &mut row),
            Err(Error::MissingWriter)
        );
        let (mut s, mut row, w) = initialized();
        step(&mut s[0], WgmmaFence);
        assert_eq!(touch(&mut s[0], ss(), &mut row), Ok(w));
        step(&mut s[0], WgmmaCommitGroup);
        step(&mut s[0], WgmmaWaitGroup { max_pending: 0 });
        assert_eq!(touch(&mut s[4], store(), &mut row), Err(Error::Conflict));
        let (mut s, mut row, _) = initialized();
        touch(&mut s[4], store(), &mut row).unwrap();
        step(&mut s[4], FenceProxyAsyncSharedCta);
        assert_eq!(touch(&mut s[5], store(), &mut row), Err(Error::Conflict));
        assert_eq!(touch(&mut s[5], load(), &mut row), Err(Error::Conflict));
        step(&mut s[0], WgmmaFence);
        assert_eq!(touch(&mut s[0], ss(), &mut row), Err(Error::Conflict));
    }

    #[test]
    fn another_streams_covering_wait_cannot_retire_a_reader() {
        let (mut s, mut row, _) = initialized();
        for stream in &mut s {
            step(stream, WgmmaFence);
            touch(stream, ss(), &mut row).unwrap();
            step(stream, WgmmaCommitGroup);
        }
        for stream in &mut s[4..] {
            step(stream, WgmmaWaitGroup { max_pending: 0 });
        }
        let release = cut(&mut s, 1);
        assert_eq!(row.close(&release), Err(Error::Pending));
        assert_eq!(touch(&mut s[4], store(), &mut row), Err(Error::Position));
        step(&mut s[0], WgmmaWaitGroup { max_pending: 0 });
        assert!(Release::check(&s, 1, 7).is_none());
    }

    #[test]
    fn a_late_rs_reader_survives_synchronous_reads_and_earlier_waits() {
        let (mut streams, mut row, writer) = initialized();
        for s in &mut streams[..4] {
            step(s, WgmmaFence);
            assert_eq!(touch(s, ss(), &mut row), Ok(writer));
            step(s, WgmmaCommitGroup);
            step(s, WgmmaWaitGroup { max_pending: 0 });
        }
        for s in &mut streams[4..] {
            step(s, WgmmaFence);
            let rs = WgmmaMmaAsyncRsBf16 {
                d_regs: (0..4).map(|id| RegF32 { id }).collect::<Vec<_>>().into(),
                a_r4: [0, 1, 2, 3].map(|id| Reg32 { id }),
                desc_b: Reg64 { id: 1 },
                n_dim: 8,
                scale_d: false,
                trans_b: false,
            };
            let event = step(s, rs).unwrap();
            assert_eq!(row.attempt(&event), Ok(writer));
            step(s, WgmmaCommitGroup);
            assert!(!s.registers().clock().complete(event.ticket().unwrap()));
        }
        assert_eq!(touch(&mut streams[0], load(), &mut row), Ok(writer));
        assert_eq!(row.close(&cut(&mut streams, 1)), Err(Error::Pending));
    }

    #[test]
    fn open_and_younger_batches_are_not_freed_by_an_older_wait() {
        for (commits, depth, expected) in [(0, 0, false), (1, 1, false), (2, 1, true)] {
            let (mut s, mut row, _) = initialized();
            let stream = &mut s[0];
            step(stream, WgmmaFence);
            touch(stream, ss(), &mut row).unwrap();
            step(stream, WgmmaCommitGroup);
            touch(stream, ss(), &mut row).unwrap();
            for _ in 0..commits {
                step(stream, WgmmaCommitGroup);
            }
            step(stream, WgmmaWaitGroup { max_pending: depth });
            assert_eq!(
                row.close(&cut(&mut s, 1)),
                if expected {
                    Ok(())
                } else {
                    Err(Error::Pending)
                }
            );
        }
    }

    #[test]
    fn unrelated_younger_batch_does_not_block_a_retired_row() {
        let (mut s, mut first, _) = initialized();
        let mut second = Row::empty();
        touch(&mut s[4], store(), &mut second).unwrap();
        step(&mut s[4], FenceProxyAsyncSharedCta);
        second.close(&cut(&mut s, 1)).unwrap();
        let stream = &mut s[0];
        step(stream, WgmmaFence);
        touch(stream, ss(), &mut first).unwrap();
        step(stream, WgmmaCommitGroup);
        touch(stream, ss(), &mut second).unwrap();
        step(stream, WgmmaCommitGroup);
        step(stream, WgmmaWaitGroup { max_pending: 1 });
        let release = cut(&mut s, 2);
        assert_eq!(first.close(&release), Ok(()));
        assert_eq!(second.close(&release), Err(Error::Pending));
    }

    #[test]
    fn bad_step_stamp_or_rendezvous_confers_no_authority() {
        let mut s = warps();
        let mut row = Row::empty();
        assert_eq!(
            s[0].advance(0, 7, &ss()),
            Err(Error::Register(RegisterError::MissingFence))
        );
        let w = step(&mut s[4], store()).unwrap();
        row.attempt(&w).unwrap();
        assert_eq!(
            s[4].advance(0, 7, &FenceProxyAsyncSharedCta),
            Err(Error::Position)
        );
        for stream in &mut s[..7] {
            step(stream, BarSync);
        }
        assert!(Release::check(&s, 0, 7).is_none());
        step(&mut s[7], BarSync);
        assert!(Release::check(&s, 1, 7).is_none());
        assert!(Release::check(&s, 0, 6).is_none());
        s.swap(0, 4);
        assert!(Release::check(&s, 0, 7).is_none());
        s.swap(0, 4);
        row.close(&Release::check(&s, 0, 7).unwrap()).unwrap();
        assert_eq!(row.attempt(&w), Err(Error::Position));
        step(&mut s[0], WgmmaFence);
        assert_eq!(touch(&mut s[0], ss(), &mut row), Err(Error::MissingProxy));
    }
}
