//! Each rank supplies an input tile, two mailbox slots and an output tile.
//! Logical BF16 elements and flag words start at distinct 16-byte boundaries.
use super::epoch::Epoch;
use verikernel_model::launch::TargetArch;
use vstd::prelude::*;

verus! {

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Family {
    /// Reduce every column directly on every rank.
    AllReduce,
    /// Reduce the home column, publish it and gather the other results.
    TwoShotAllReduce,
    /// Rank r reduces column r from all inputs into output r on that rank.
    ReduceScatter,
    /// Read column j from rank j into every rank's output column j.
    AllGather,
}

/// The first three addresses are the read-only tables for inputs, mailboxes
/// and outputs, respectively. Each subsequent triple gives that rank's
/// buffer addresses in the same order. Addresses share one virtual space.
/// All bases are 16-byte aligned and nonzero. For N ranks, tables take
/// 8N bytes each and the three buffers take 16N, 32N and 16N bytes.
#[derive(Debug)]
pub struct Layout {
    pub world_size: u32,
    pub lane: u32,
    pub target: TargetArch,
    pub addresses: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub world_size: u32,
    pub family: Family,
    pub epoch: Epoch,
}

impl Plan {
    pub open spec fn valid(self) -> bool {
        &&& supported(self.world_size as int)
        &&& self.epoch.slot < 2
        &&& 1 <= self.epoch.word <= 2
    }

    pub open spec fn flag_offset(self, sender: int) -> int {
        16 * (self.epoch.slot as int * self.world_size as int + sender)
    }
}

pub open spec fn supported(n: int) -> bool {
    n == 2 || n == 4 || n == 8
}

pub open spec fn extent(n: int, port: int) -> int {
    if port == 1 {
        32 * n
    } else {
        16 * n
    }
}

pub open spec fn region_size(n: int, i: int) -> int {
    if i < 3 {
        8 * n
    } else {
        extent(n, i % 3)
    }
}

pub open spec fn disjoint(a: int, wa: int, b: int, wb: int) -> bool {
    a + wa <= b || b + wb <= a
}

impl Layout {
    pub open spec fn addr(&self, i: int) -> int {
        self.addresses@[i] as int
    }

    pub open spec fn base(&self, port: int, rank: int) -> int {
        self.addr(3 + 3 * rank + port)
    }

    pub open spec fn size(&self, i: int) -> int {
        region_size(self.world_size as int, i)
    }

    pub open spec fn separate(&self, i: int, j: int) -> bool {
        disjoint(self.addr(i), self.size(i), self.addr(j), self.size(j))
    }

    pub open spec fn valid(&self) -> bool {
        &&& supported(self.world_size as int) && self.lane == 0
        &&& self.target is Sm90a || self.target is Sm120a
        &&& self.addresses@.len() == 3 + 3 * self.world_size
        &&& forall|i: int|
            0 <= i < self.addresses@.len() ==> {
                let a = #[trigger] self.addr(i);
                &&& a > 0 && a % 16 == 0
                &&& a + self.size(i) <= 18446744073709551616
            }
        &&& forall|i: int, j: int|
            0 <= i < j < self.addresses@.len() ==> #[trigger] self.separate(i, j)
    }

    fn bytes(&self, i: usize) -> (size: u64)
        requires
            supported(self.world_size as int),
        ensures
            size == self.size(i as int),
            size > 0,
    {
        let scale = if i < 3 {
            8
        } else if i % 3 == 1 {
            32
        } else {
            16
        };
        scale * self.world_size as u64
    }

    pub(super) fn check(&self) -> (ok: bool)
        ensures
            ok ==> self.valid(),
    {
        if !matches!(self.world_size, 2 | 4 | 8) || self.lane != 0
            || !matches!(self.target, TargetArch::Sm90a | TargetArch::Sm120a)
            || self.addresses.len() != 3 + 3 * self.world_size as usize {
            return false;
        }
        let mut i = 0usize;
        while i < self.addresses.len()
            invariant
                supported(self.world_size as int),
                i <= self.addresses.len(),
                forall|k: int|
                    0 <= k < i ==> {
                        let a = #[trigger] self.addr(k);
                        &&& a > 0 && a % 16 == 0
                        &&& a + self.size(k) <= 18446744073709551616
                    },
                forall|k: int, j: int| 0 <= k < j < i ==> #[trigger] self.separate(k, j),
            decreases self.addresses.len() - i,
        {
            let a = self.addresses[i];
            let w = self.bytes(i);
            if a == 0 || a % 16 != 0 || u64::MAX - a < w - 1 {
                return false;
            }
            let mut j = 0usize;
            while j < i
                invariant
                    supported(self.world_size as int),
                    j <= i < self.addresses.len(),
                    a == self.addr(i as int),
                    w == self.size(i as int),
                    forall|k: int| 0 <= k < j ==> #[trigger] self.separate(k, i as int),
                decreases i - j,
            {
                let b = self.addresses[j];
                if (b <= a && a - b < self.bytes(j)) || (a < b && b - a < w) {
                    return false;
                }
                assert(self.separate(j as int, i as int));
                j += 1;
            }
            i += 1;
        }
        true
    }
}

/// An individual transfer stays inside the corresponding physical allocation.
pub open spec fn within(l: &Layout, index: int, a: int, w: int) -> bool {
    &&& 0 <= index < l.addresses@.len() && w > 0
    &&& l.addr(index) <= a && a + w <= l.addr(index) + l.size(index)
}

pub proof fn lemma_regions(l: &Layout, i: int, j: int)
    requires
        l.valid(),
        0 <= i < l.addresses@.len(),
        0 <= j < l.addresses@.len(),
        i != j,
    ensures
        l.separate(i, j),
{
    if j < i {
        assert(l.separate(j, i));
    }
}

pub proof fn lemma_buffer(l: &Layout, b: int, k: int)
    requires
        l.valid(),
        0 <= b < 3,
        0 <= k < l.world_size,
    ensures
        3 <= 3 + 3 * k + b < l.addresses@.len(),
        l.size(3 + 3 * k + b) == extent(l.world_size as int, b),
        0 < l.base(b, k) && l.base(b, k) % 16 == 0,
        l.base(b, k) + extent(l.world_size as int, b) <= 18446744073709551616,
{
    assert((3 + 3 * k + b) % 3 == b);
}

} // verus!
