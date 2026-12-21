//! Relate a tuple of completed rank traces to system-wide locations.
use super::binding::*;
use super::cell::*;
use super::image::*;
use super::journal::*;
use super::layout::*;
use super::program::*;
use verikernel_model::coherence::sys::*;
use vstd::prelude::*;

verus! {

pub ghost struct History {
    pub a: Scene,
    pub logs: Seq<Log>,
    /// Each cell has only one writer. Any positive stamp names its write.
    pub tags: spec_fn(Cell) -> nat,
}

pub open spec fn at(r: int, i: int) -> SysLoc {
    SysLoc { rank: r, thread: 0, idx: i }
}

pub open spec fn no_bars() -> CtaBarStep {
    |_: int, _: int, _: nat| None
}

impl History {
    pub open spec fn valid(self) -> bool {
        &&& self.a.valid()
        &&& self.logs.len() == self.a.n()
        &&& forall|r: int|
            0 <= r < self.logs.len() ==> complete(self.a.plan, r, #[trigger] self.logs[r])
    }

    pub open spec fn tagged(self, r: int, i: int) -> SysAccess {
        let e = self.logs[r][i];
        let x = e.access(self.a, r);
        let cell = e.kind.cell(self.a.plan, r);
        SysAccess {
            stamp: if x.stamp == 0 {
                0
            } else {
                1 + (self.tags)(cell)
            },
            ..x
        }
    }

    pub open spec fn h(self) -> SysHistory {
        Seq::new(
            self.logs.len(),
            |r: int| seq![Seq::new(self.logs[r].len(), |i: int| self.tagged(r, i))],
        )
    }

    pub open spec fn op(self, x: SysLoc) -> Transfer {
        self.logs[x.rank][x.idx].kind
    }

    pub open spec fn cell(self, x: SysLoc) -> Cell {
        self.op(x).cell(self.a.plan, x.rank)
    }

    pub open spec fn rel(self, c: int, q: int) -> SysLoc {
        at(c, self.a.plan.release(c, q))
    }

    pub open spec fn acq(self, q: int, c: int, t: int) -> SysLoc {
        at(q, self.a.plan.probe(q, c, t))
    }

    pub open spec fn store(self, r: int, j: int) -> SysLoc {
        at(r, self.a.plan.write(r, j))
    }
}

pub proof fn lookup(s: History, x: SysLoc)
    requires
        s.valid(),
        present(s.h(), x),
    ensures
        0 <= x.rank < s.a.n(),
        x.thread == 0,
        0 <= x.idx < s.logs[x.rank].len(),
        s.op(x).placed(s.a.plan, x.rank, x.idx),
        access(s.h(), x) == s.tagged(x.rank, x.idx),
        0 < s.cell(x).width() <= 8,
{
    assert(s.h()[x.rank].len() == 1);
    assert(s.h()[x.rank][0].len() == s.logs[x.rank].len());
    assert(s.op(x).placed(s.a.plan, x.rank, x.idx));
}

pub proof fn same(s: History, x: SysLoc, y: SysLoc)
    requires
        s.valid(),
        present(s.h(), x),
        present(s.h(), y),
        byte_overlaps(access(s.h(), x).event, access(s.h(), y).event) || same_cell(
            access(s.h(), x).event,
            access(s.h(), y).event,
        ),
    ensures
        s.cell(x) == s.cell(y),
        same_cell(access(s.h(), x).event, access(s.h(), y).event),
{
    lookup(s, x);
    lookup(s, y);
    lemma_distinct(&s.a.layout, s.cell(x), s.cell(y));
}

pub proof fn one_writer(s: History, x: SysLoc, y: SysLoc)
    requires
        s.valid(),
        present(s.h(), x),
        present(s.h(), y),
        access(s.h(), x).event.is_write,
        access(s.h(), y).event.is_write,
        byte_overlaps(access(s.h(), x).event, access(s.h(), y).event) || same_cell(
            access(s.h(), x).event,
            access(s.h(), y).event,
        ),
    ensures
        x == y,
{
    same(s, x, y);
    lookup(s, x);
    lookup(s, y);
    match s.op(x) {
        Transfer::Publish(q) => {
            assert(s.op(y) == Transfer::Publish(q));
        },
        Transfer::Store(j) => {
            assert(s.op(y) == Transfer::Store(j));
        },
        _ => {},
    }
}

pub proof fn positions(s: History, c: int, q: int, t: int)
    requires
        s.valid(),
        pair(s.a.plan, c, q),
        0 <= t < 4,
    ensures
        present(s.h(), s.rel(c, q)),
        s.op(s.rel(c, q)) == Transfer::Publish(q),
        present(s.h(), s.acq(q, c, t)),
        s.op(s.acq(q, c, t)) == Transfer::Probe(c, t),
        (s.a.delay)(q as nat, c as nat) <= t ==> synchronizes(s.h(), s.rel(c, q), s.acq(q, c, t))
            && write_source(s.h(), s.acq(q, c, t), s.rel(c, q)),
{
    let p = s.a.plan;
    lemma_pair(p, c, q);
    lemma_pair(p, q, c);
    let k = partner(q, ordinal(q, c));
    assert(recorded(s.logs[q], p.probe(q, k, t), Transfer::Probe(k, t)));
    assert(recorded(s.logs[c], p.release(c, q), Transfer::Publish(q)));
    lookup(s, s.rel(c, q));
    lookup(s, s.acq(q, c, t));
}

pub proof fn stored(s: History, r: int, j: int)
    requires
        s.valid(),
        0 <= r < s.a.n(),
        s.a.plan.produces(r, j),
    ensures
        present(s.h(), s.store(r, j)),
        s.op(s.store(r, j)) == Transfer::Store(j),
        access(s.h(), s.store(r, j)).event.is_write,
        access(s.h(), s.store(r, j)).event.addr == Cell::Output(r, j).addr(&s.a.layout),
        access(s.h(), s.store(r, j)).event.bytes == half_bytes(s.a.result(j)),
{
    assert(done(s.a.plan, r, s.logs[r], j));
    assert(recorded(s.logs[r], s.a.plan.write(r, j), Transfer::Store(j)));
    lookup(s, s.store(r, j));
}

pub proof fn buffers(s: History)
    requires
        s.valid(),
    ensures
        writes_in_buffers(s.a, s.h()),
{
    let l = s.a.layout;
    assert forall|x: SysLoc| present(s.h(), x) implies {
        let e = (#[trigger] access(s.h(), x)).event;
        e.is_write ==> exists|i: int| 3 <= i && #[trigger] within(&l, i, e.addr, e.width as int)
    } by {
        lookup(s, x);
        let e = access(s.h(), x).event;
        if e.is_write {
            let k = s.cell(x);
            lemma_cell(&l, k);
            assert(3 <= k.region() && within(&l, k.region(), e.addr, e.width as int));
        }
    }
}

pub proof fn sources(s: History)
    requires
        s.valid(),
    ensures
        cells_aligned(s.h()),
        reads_from(s.h(), s.a.init()),
{
    let h = s.h();
    assert forall|x: SysLoc, y: SysLoc|
        #![trigger access(h,x),access(h,y)]
        present(h, x) && present(h, y) && byte_overlaps(
            access(h, x).event,
            access(h, y).event,
        ) implies same_cell(access(h, x).event, access(h, y).event) by {
        same(s, x, y);
    }
    assert forall|x: SysLoc, y: SysLoc|
        #![trigger access(h,x),access(h,y)]
        present(h, x) && present(h, y) && access(h, x).event.is_write && access(h, y).event.is_write
            && same_cell(access(h, x).event, access(h, y).event) implies x == y by {
        one_writer(s, x, y);
    }
    assert forall|x: SysLoc| present(h, x) implies {
        let a = #[trigger] access(h, x);
        if a.event.is_write {
            a.stamp > 0
        } else if a.stamp == 0 {
            a.event.bytes == verikernel_model::operational::spec_access_bytes(
                s.a.init(),
                a.event.addr,
                a.event.width,
            )
        } else {
            exists|w: SysLoc| #[trigger] write_source(h, x, w)
        }
    } by {
        lookup(s, x);
        match s.op(x) {
            Transfer::Probe(c, t) => {
                positions(s, c, x.rank, t);
                assert(s.acq(x.rank, c, t) == x);
            },
            Transfer::Gather(j) => {
                stored(s, j, j);
                assert(write_source(h, x, s.store(j, j)));
            },
            _ => {},
        }
    }
}

} // verus!
