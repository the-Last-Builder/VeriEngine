//! Map a logical page and word to its unique byte address in the shared
//! paged arena. Padding is never part of a kernel's FP32 tensor.
use super::layout::*;
use super::*;
use vstd::prelude::*;

verus! {

pub open spec fn allocated(slots: Seq<Slot>, p: Page) -> bool {
    let s = slots[p.slot as int];
    &&& p.slot < slots.len()
    &&& s.role is Paged
    &&& p.index < s.role->Paged_capacity
    &&& 0 < bytes(&s)
}

pub open spec fn base(slots: Seq<Slot>, p: Page) -> int {
    p.index * stride(slots) + prefix(slots, p.slot as int)
}

pub open spec fn word(slots: Seq<Slot>, p: Page, k: int) -> int {
    base(slots, p) + 4 * k
}

pub open spec fn cell(slots: Seq<Slot>, p: Page, k: int, addr: int) -> bool {
    &&& allocated(slots, p)
    &&& 0 <= k
    &&& 4 * k + 4 <= bytes(&slots[p.slot as int])
    &&& word(slots, p, k) == addr
}

proof fn bounds(slots: Seq<Slot>, lo: int, hi: int)
    requires
        0 <= lo <= hi <= slots.len(),
    ensures
        prefix(slots, lo) <= prefix(slots, hi),
        lo < hi ==> prefix(slots, lo) + bytes(&slots[lo]) <= prefix(slots, hi),
    decreases hi - lo,
{
    if lo < hi {
        let n = bytes(&slots[lo]);
        assert(n >= 0);
        assert(align(n, 128) >= n);
        bounds(slots, lo + 1, hi);
    }
}

proof fn range(slots: Seq<Slot>, p: Page)
    requires
        allocated(slots, p),
    ensures
        0 <= prefix(slots, p.slot as int),
        prefix(slots, p.slot as int) + bytes(&slots[p.slot as int]) <= stride(slots),
        stride(slots) > 0,
{
    let i = p.slot as int;
    let n = slots.len() as int;
    bounds(slots, 0, i);
    bounds(slots, i, n);
    assert(align(prefix(slots, n), 4096) >= prefix(slots, n));
}

pub proof fn within_arena(l: &Layout, slots: Seq<Slot>, p: Page)
    requires
        l.describes(slots),
        allocated(slots, p),
    ensures
        0 <= base(slots, p),
        base(slots, p) + bytes(&slots[p.slot as int]) <= u64::MAX,
{
    let i = p.slot as int;
    l.capacity(slots, i);
    range(slots, p);
    let size = stride(slots);
    let n = slots[i].role->Paged_capacity;
    assert(0 <= p.index * size && p.index * size + size <= size * n) by (nonlinear_arith)
        requires
            0 < size,
            0 <= p.index < n,
    ;
}

pub open spec fn before(a: Page, b: Page) -> bool {
    a.index < b.index || (a.index == b.index && a.slot < b.slot)
}

/// A full tensor write stays strictly before the next plane or page.
pub proof fn separate(slots: Seq<Slot>, a: Page, b: Page)
    requires
        allocated(slots, a),
        allocated(slots, b),
        before(a, b),
    ensures
        base(slots, a) + bytes(&slots[a.slot as int]) <= base(slots, b),
{
    if a.index < b.index {
        range(slots, a);
        range(slots, b);
        let d = stride(slots);
        assert(a.index * d + d <= b.index * d) by (nonlinear_arith)
            requires
                d > 0,
                a.index < b.index,
        ;
    } else {
        bounds(slots, a.slot as int, b.slot as int);
    }
}

pub proof fn unique(slots: Seq<Slot>, p: Page, k: int, q: Page, j: int, addr: int)
    requires
        cell(slots, p, k, addr),
        cell(slots, q, j, addr),
    ensures
        p == q,
        k == j,
{
    if before(p, q) {
        separate(slots, p, q);
    } else if before(q, p) {
        separate(slots, q, p);
    }
}

pub open spec fn load(slots: Seq<Slot>, m: frame::Memory, addr: int) -> int {
    let loc = choose|x: (Page, int)| #[trigger] cell(slots, x.0, x.1, addr);
    m(loc.0, seq![loc.1])
}

proof fn read(slots: Seq<Slot>, m: frame::Memory, p: Page, k: int, addr: int)
    requires
        cell(slots, p, k, addr),
    ensures
        load(slots, m, addr) == m(p, seq![k]),
{
    let loc = choose|x: (Page, int)| #[trigger] cell(slots, x.0, x.1, addr);
    assert(cell(slots, (p, k).0, (p, k).1, addr));
    assert(exists|x: (Page, int)| #[trigger] cell(slots, x.0, x.1, addr));
    unique(slots, p, k, loc.0, loc.1, addr);
}

/// The state layout has to persist across the boundary. Either step may
/// independently change its dispatch, transient buffers and active set.
pub proof fn inactive(
    first: &frame::Trace,
    second: &frame::Trace,
    initial: frame::Memory,
    p: Page,
    k: int,
    addr: int,
)
    requires
        frame::valid(first),
        frame::valid(second),
        cell(first.step.slots@, p, k, addr),
        cell(second.step.slots@, p, k, addr),
        !second.step.writes@.contains(p),
    ensures
        load(second.step.slots@, frame::next(second, frame::next(first, initial)), addr) == load(
            first.step.slots@,
            frame::next(first, initial),
            addr,
        ),
{
    let mid = frame::next(first, initial);
    read(first.step.slots@, mid, p, k, addr);
    read(second.step.slots@, frame::next(second, mid), p, k, addr);
    frame::consecutive(first, second, initial, p, seq![k]);
}

} // verus!
