//! Bounds and ownership for every committed access in the group.
use super::cell::*;
use super::history::*;
use super::image::*;
use super::journal::*;
use super::layout::*;
use verikernel_model::coherence::sys::*;
use vstd::prelude::*;

verus! {

impl Scene {
    pub open spec fn permits(self, h: SysHistory, x: SysLoc, k: Cell) -> bool {
        let e = access(h, x).event;
        let p = self.plan;
        &&& x.thread == 0 && 0 <= x.rank < self.n()
        &&& k.valid(self.n())
        &&& e.addr == k.addr(&self.layout) && e.width == k.width()
        &&& within(&self.layout, k.region(), e.addr, e.width as int)
        &&& if k is Table {
            e.addr % 8 == 0
        } else {
            e.addr % 16 == 0
        }
        &&& match k {
            Cell::Table(..) | Cell::Input(..) => !e.is_write,
            Cell::Output(r, j) => if e.is_write {
                r == x.rank && p.produces(r, j) && x.idx == p.write(r, j)
            } else {
                p.family is TwoShotAllReduce && r == j && pair(p, x.rank, r) && x.idx
                    == p.read_shard(x.rank, j)
            },
            Cell::Flag(q, c, slot) => {
                &&& slot == p.epoch.slot && pair(p, c, q)
                &&& if e.is_write {
                    x.rank == c && x.idx == p.release(c, q) && access(h, x).order == Some(true)
                } else {
                    x.rank == q && p.probe(q, c, 0) <= x.idx <= p.probe(q, c, 3) && access(
                        h,
                        x,
                    ).order == Some(false)
                }
            },
        }
    }

    pub open spec fn bounded_accesses(self, h: SysHistory) -> bool {
        forall|x: SysLoc| #[trigger]
            present(h, x) ==> exists|k: Cell| #[trigger] self.permits(h, x, k)
    }
}

pub proof fn footprint(s: History)
    requires
        s.valid(),
    ensures
        s.a.bounded_accesses(s.h()),
{
    let a = s.a;
    let h = s.h();
    assert forall|x: SysLoc| #[trigger] present(h, x) implies exists|k: Cell| #[trigger]
        a.permits(h, x, k) by {
        lookup(s, x);
        let k = s.cell(x);
        lemma_cell(&a.layout, k);
        assert(a.permits(h, x, k)) by {
            match s.op(x) {
                Transfer::Publish(_) => {},
                Transfer::Probe(..) => {},
                Transfer::Gather(_) => {},
                Transfer::Store(_) => {},
                _ => {},
            }
        }
    }
}

} // verus!
