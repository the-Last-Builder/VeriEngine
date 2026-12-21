//! Logical access footprints. A table entry identifies a rank. A buffer
//! displacement identifies either a shard or a (slot, sender) mailbox.
use super::layout::*;
use vstd::prelude::*;

verus! {

pub ghost enum Cell {
    Table(int, int),
    Input(int, int),
    Output(int, int),
    Flag(int, int, int),
}

impl Cell {
    pub open spec fn valid(self, n: int) -> bool {
        match self {
            Self::Table(b, k) => 0 <= b < 3 && 0 <= k < n,
            Self::Input(k, j) | Self::Output(k, j) => 0 <= k < n && 0 <= j < n,
            Self::Flag(q, c, s) => 0 <= q < n && 0 <= c < n && 0 <= s < 2,
        }
    }

    pub open spec fn region(self) -> int {
        match self {
            Self::Table(b, _) => b,
            Self::Input(k, _) => 3 + 3 * k,
            Self::Output(k, _) => 5 + 3 * k,
            Self::Flag(q, _, _) => 4 + 3 * q,
        }
    }

    pub open spec fn offset(self, n: int) -> int {
        match self {
            Self::Table(_, k) => 8 * k,
            Self::Input(_, j) | Self::Output(_, j) => 16 * j,
            Self::Flag(_, c, s) => 16 * (s * n + c),
        }
    }

    pub open spec fn addr(self, l: &Layout) -> int {
        l.addr(self.region()) + self.offset(l.world_size as int)
    }

    pub open spec fn width(self) -> nat {
        match self {
            Self::Table(..) => 8,
            Self::Flag(..) => 4,
            _ => 2,
        }
    }

    pub open spec fn writable(self) -> bool {
        self is Flag || self is Output
    }
}

pub proof fn lemma_cell(l: &Layout, x: Cell)
    requires
        l.valid(),
        x.valid(l.world_size as int),
    ensures
        within(l, x.region(), x.addr(l), 8),
        0 < x.addr(l) && x.addr(l) + 8 <= 18446744073709551616,
        x.addr(l) % 8 == 0,
        !(x is Table) ==> x.addr(l) % 16 == 0,
        0 < x.width() <= 8,
{
    let n = l.world_size as int;
    match x {
        Cell::Input(k, _) => {
            lemma_buffer(l, 0, k);
        },
        Cell::Flag(q, c, s) => {
            lemma_buffer(l, 1, q);
            assert(s == 0 || s == 1);
            assert(0 <= s * n + c < 2 * n);
        },
        Cell::Output(k, _) => {
            lemma_buffer(l, 2, k);
        },
        Cell::Table(_, _) => {},
    }
}

pub proof fn lemma_distinct(l: &Layout, x: Cell, y: Cell)
    requires
        l.valid(),
        x.valid(l.world_size as int),
        y.valid(l.world_size as int),
        x.addr(l) < y.addr(l) + 8,
        y.addr(l) < x.addr(l) + 8,
    ensures
        x == y,
{
    lemma_cell(l, x);
    lemma_cell(l, y);
    if x.region() != y.region() {
        lemma_regions(l, x.region(), y.region());
        assert(false);
    }
    assert(x.addr(l) == y.addr(l));
    assert(x.offset(l.world_size as int) == y.offset(l.world_size as int));
    if let Cell::Flag(_, c, s) = x {
        if let Cell::Flag(_, d, t) = y {
            assert(s == 0 || s == 1);
            assert(t == 0 || t == 1);
            assert(c == d && s == t);
        }
    }
}

} // verus!
