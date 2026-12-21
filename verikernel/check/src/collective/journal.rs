//! Event positions in each rank's memory trace, independent of instruction
//! numbering. Each data transfer and release has a preceding table read.
use super::cell::*;
use super::image::*;
use super::layout::*;
use super::program::*;
use verikernel_model::coherence::sys::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

pub ghost enum Transfer {
    Table(int, int),
    Input(int, int),
    Publish(int),
    Probe(int, int),
    Gather(int),
    Store(int),
}

pub ghost struct Entry {
    pub step: nat,
    pub kind: Transfer,
}

pub type Log = Seq<Entry>;

pub open spec fn pair(p: Plan, r: int, k: int) -> bool {
    0 <= r < p.world_size && 0 <= k < p.world_size && r != k
}

impl Plan {
    pub open spec fn outgoing(self) -> int {
        if self.family is TwoShotAllReduce {
            2 * self.world_size as int + 2
        } else {
            0
        }
    }

    pub open spec fn incoming(self) -> int {
        self.outgoing() + 2 * (self.world_size - 1)
    }

    pub open spec fn tail(self) -> int {
        self.incoming() + 5 * (self.world_size - 1)
    }

    pub open spec fn release(self, c: int, q: int) -> int {
        self.outgoing() + 2 * ordinal(c, q) + 1
    }

    pub open spec fn probe(self, q: int, c: int, t: int) -> int {
        self.incoming() + 5 * ordinal(q, c) + 1 + t
    }

    pub open spec fn produces(self, r: int, j: int) -> bool {
        0 <= j < self.world_size && (self.family is ReduceScatter ==> j == r)
    }

    pub open spec fn write(self, r: int, j: int) -> int {
        let m = 2 * self.world_size as int + 2;
        match self.family {
            Family::AllReduce => self.tail() + j * m + m - 1,
            Family::ReduceScatter => self.tail() + m - 1,
            Family::TwoShotAllReduce => if r == j {
                m - 1
            } else {
                self.tail() + 4 * ordinal(r, j) + 3
            },
            Family::AllGather => self.tail() + 4 * j + 3,
        }
    }

    pub open spec fn read_shard(self, r: int, j: int) -> int {
        self.tail() + 4 * ordinal(r, j) + 1
    }

    pub open spec fn output_events(self) -> int {
        if self.family is ReduceScatter || self.family is AllReduce {
            2 * self.world_size as int + 2
        } else {
            4
        }
    }

    pub open spec fn total(self) -> int {
        self.tail() + self.count() * self.output_events()
    }
}

pub open spec fn half_bytes(b: int) -> Seq<int> {
    seq![b % 256, b / 256]
}

impl Transfer {
    pub open spec fn cell(self, p: Plan, r: int) -> Cell {
        match self {
            Self::Table(b, k) => Cell::Table(b, k),
            Self::Input(k, j) => Cell::Input(k, j),
            Self::Publish(q) => Cell::Flag(q, r, p.epoch.slot as int),
            Self::Probe(c, _) => Cell::Flag(r, c, p.epoch.slot as int),
            Self::Gather(j) => Cell::Output(j, j),
            Self::Store(j) => Cell::Output(r, j),
        }
    }

    pub open spec fn placed(self, p: Plan, r: int, i: int) -> bool {
        &&& self.cell(p, r).valid(p.world_size as int)
        &&& match self {
            Self::Publish(q) => pair(p, r, q) && i == p.release(r, q),
            Self::Probe(c, t) => pair(p, r, c) && 0 <= t < 4 && i == p.probe(r, c, t),
            Self::Gather(j) => p.family is TwoShotAllReduce && pair(p, r, j) && i == p.read_shard(
                r,
                j,
            ),
            Self::Store(j) => p.produces(r, j) && i == p.write(r, j),
            _ => true,
        }
    }

    pub open spec fn order(self) -> Option<bool> {
        match self {
            Self::Publish(_) => Some(true),
            Self::Probe(..) => Some(false),
            _ => None,
        }
    }

    pub open spec fn written(self) -> bool {
        self is Publish || self is Store
    }

    pub open spec fn fresh(self, a: Scene, r: int) -> bool {
        match self {
            Self::Probe(c, t) => (a.delay)(r as nat, c as nat) <= t,
            Self::Table(..) | Self::Input(..) => false,
            _ => true,
        }
    }

    pub open spec fn bytes(self, a: Scene, r: int) -> Seq<int> {
        let x = self.cell(a.plan, r);
        if !self.fresh(a, r) {
            spec_access_bytes(a.init(), x.addr(&a.layout), x.width())
        } else if let Cell::Output(_, j) = x {
            half_bytes(a.result(j))
        } else {
            spec_u32_le_bytes(a.plan.epoch.word as int)
        }
    }
}

impl Entry {
    pub open spec fn access(self, a: Scene, r: int) -> SysAccess {
        let x = self.kind.cell(a.plan, r);
        SysAccess {
            event: MemoryEvent {
                pc: self.step,
                step_index: self.step,
                addr: x.addr(&a.layout),
                width: x.width(),
                is_write: self.kind.written(),
                bytes: self.kind.bytes(a, r),
            },
            order: self.kind.order(),
            stamp: if self.kind.fresh(a, r) {
                1
            } else {
                0
            },
        }
    }
}

pub open spec fn recorded(log: Log, index: int, op: Transfer) -> bool {
    0 <= index < log.len() && log[index].kind == op
}

pub open spec fn sent(p: Plan, r: int, log: Log, count: int) -> bool {
    forall|i: int|
        0 <= i < count ==> {
            let q = #[trigger] partner(r, i);
            recorded(log, p.release(r, q), Transfer::Publish(q))
        }
}

pub open spec fn probed(p: Plan, r: int, log: Log, count: int) -> bool {
    forall|i: int, t: int|
        0 <= i < count && 0 <= t < 4 ==> #[trigger] recorded(
            log,
            p.probe(r, partner(r, i), t),
            Transfer::Probe(partner(r, i), t),
        )
}

pub open spec fn done(p: Plan, r: int, log: Log, j: int) -> bool {
    &&& recorded(log, p.write(r, j), Transfer::Store(j))
    &&& p.family is TwoShotAllReduce && j != r ==> recorded(
        log,
        p.read_shard(r, j),
        Transfer::Gather(j),
    )
}

pub open spec fn produced(p: Plan, r: int, log: Log) -> bool {
    forall|j: int| p.produces(r, j) ==> #[trigger] done(p, r, log, j)
}

pub open spec fn complete(p: Plan, r: int, log: Log) -> bool {
    &&& log.len() == p.total()
    &&& forall|i: int| 0 <= i < log.len() ==> (#[trigger] log[i]).kind.placed(p, r, i)
    &&& sent(p, r, log, p.world_size - 1)
    &&& probed(p, r, log, p.world_size - 1)
    &&& produced(p, r, log)
}

pub proof fn lemma_pair(p: Plan, r: int, k: int)
    requires
        pair(p, r, k),
    ensures
        0 <= ordinal(r, k) < p.world_size - 1,
        partner(r, ordinal(r, k)) == k,
        p.outgoing() <= p.release(r, k) < p.incoming(),
        p.incoming() <= p.probe(r, k, 0) && p.probe(r, k, 3) < p.tail(),
        p.family is TwoShotAllReduce ==> p.write(r, r) < p.outgoing() && p.tail() <= p.read_shard(
            r,
            k,
        ),
{
}

pub proof fn lemma_partner(p: Plan, r: int, i: int)
    requires
        0 <= r < p.world_size,
        0 <= i < p.world_size - 1,
    ensures
        pair(p, r, partner(r, i)),
        ordinal(r, partner(r, i)) == i,
{
}

} // verus!
