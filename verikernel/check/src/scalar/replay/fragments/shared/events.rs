//! A row can be issued before it is released. The table stores the staged
//! image through `k`; readers may use it only when no writer touched their
//! row at `k`. Identities are physical issues, never PC or data equality.
use super::super::exchange;
use super::addresses::*;
use super::*;
use crate::scalar::float::packed;
use verikernel_model::launch::{placement::Placement, CoreLaunch};
use verikernel_model::satisfaction::grouped::publication::*;
use verikernel_model::warp::matrix::*;
use verimath_check::numerics::affine::Cell;

verus! {

/// Only touches in the current generation still exclude peers. Whole
/// rows are reserved even when all eight halves happen to agree.
pub open spec fn tracked(
    m: Map<Key, Line>,
    events: Map<Issue, Access>,
    k: usize,
    key: Key,
    a: int,
) -> bool {
    forall|i: Issue|
        events.dom().contains(i) && (#[trigger] events[i]).generation == k ==> {
            let e = events[i];
            let live = m.dom().contains(key) && m[key].generation == k;
            &&& e.reads.contains(a) ==> live && m[key].read
            &&& e.writes.dom().contains(a) ==> live && !m[key].read
        }
}

pub open spec fn cell_image(
    m: Map<Key, Line>,
    events: Map<Issue, Access>,
    k: usize,
    key: Key,
    col: int,
    a: int,
    at: spec_fn(Cell) -> real,
) -> bool {
    &&& tracked(m, events, k, key, a)
    &&& m.dom().contains(key) ==> m[key].generation <= k && exchange::shared_cell(
        bits(events, k as nat + 1),
        ideals(events, k as nat + 1),
        a,
        m[key].data[col],
        at,
    )
}

pub open spec fn represents(
    l: &CoreLaunch,
    p: Placement,
    m: Map<Key, Line>,
    events: Map<Issue, Access>,
    k: usize,
    at: spec_fn(Cell) -> real,
) -> bool {
    &&& separated(events)
    &&& forall|i: Issue|
        events.dom().contains(i) ==> {
            let e = #[trigger] events[i];
            &&& e.generation <= k
            &&& forall|a: int| #[trigger]
                e.writes.dom().contains(a) ==> 0 <= a && a % 2 == 0 && a + 2 <= 4294967296
        }
    &&& forall|key: Key, col: int|
        valid(l, p, key) && 0 <= col < 8 ==> #[trigger] cell_image(
            m,
            events,
            k,
            key,
            col,
            base(l, p, key) + 2 * col,
            at,
        )
}

pub proof fn lemma_empty(l: &CoreLaunch, p: Placement, at: spec_fn(Cell) -> real)
    ensures
        represents(l, p, Map::empty(), Map::empty(), 0, at),
{
}

pub proof fn lemma_valid(
    l: &CoreLaunch,
    p: Placement,
    m: Map<Key, Line>,
    events: Map<Issue, Access>,
    k: usize,
    at: spec_fn(Cell) -> real,
)
    requires
        represents(l, p, m, events, k, at),
    ensures
        valid_shared(bits(events, k as nat)),
{
    assert forall|a: int| #[trigger] bits(events, k as nat).dom().contains(a) implies 0 <= a && a
        % 2 == 0 && a + 2 <= 4294967296 by {
        lemma_source(events, k as nat, a);
        assert(events[source(events, k as nat, a)->Some_0].writes.dom().contains(a));
    }
}

proof fn lemma_unchanged(events: Map<Issue, Access>, k: nat, a: int)
    requires
        forall|i: Issue|
            events.dom().contains(i) && (#[trigger] events[i]).generation == k
                ==> !events[i].writes.dom().contains(a),
    ensures
        source(events, k + 1, a) == source(events, k, a),
{
    assert forall|i: Issue| !#[trigger] writer(events, i, k, a) by {}
}

pub proof fn lemma_advance(
    l: &CoreLaunch,
    p: Placement,
    m: Map<Key, Line>,
    events: Map<Issue, Access>,
    k: usize,
    at: spec_fn(Cell) -> real,
)
    requires
        represents(l, p, m, events, k, at),
        k < usize::MAX,
    ensures
        represents(l, p, m, events, (k + 1) as usize, at),
{
    let n = (k + 1) as usize;
    assert forall|key: Key, col: int|
        valid(l, p, key) && 0 <= col < 8 implies #[trigger] cell_image(
        m,
        events,
        n,
        key,
        col,
        base(l, p, key) + 2 * col,
        at,
    ) by {
        let a = base(l, p, key) + 2 * col;
        assert(cell_image(m, events, k, key, col, a, at));
        lemma_unchanged(events, k as nat + 1, a);
    }
}

/// Give the physical service its *attempted* footprint, even before it looks up
/// a half. A load cannot mask a conflicting writer by failing initialization.
pub proof fn lemma_clear(
    l: &CoreLaunch,
    p: Placement,
    m: Map<Key, Line>,
    events: Map<Issue, Access>,
    k: usize,
    at: spec_fn(Cell) -> real,
    keys: Seq<Key>,
    read: bool,
)
    requires
        represents(l, p, m, events, k, at),
        located(l, p, keys),
        forall|i: int| 0 <= i < 32 ==> available(m, #[trigger] keys[i], k, read),
    ensures
        ({
            let f = footprint(addrs(l, p, keys));
            clear(
                events,
                k as nat,
                if read {
                    f
                } else {
                    Set::empty()
                },
                if read {
                    Set::empty()
                } else {
                    f
                },
            )
        }),
{
    let f = footprint(addrs(l, p, keys));
    let r = if read {
        f
    } else {
        Set::empty()
    };
    let w = if read {
        Set::empty()
    } else {
        f
    };
    assert forall|i: Issue|
        events.dom().contains(i) && (#[trigger] events[i]).generation == k implies compatible(
        r,
        w,
        events[i],
    ) by {
        assert forall|a: int| #[trigger] f.contains(a) implies !events[i].writes.dom().contains(a)
            && (read || !events[i].reads.contains(a)) by {
            let j = lemma_row(l, p, keys, a);
            let key = keys[j];
            let col = (a - base(l, p, key)) / 2;
            assert(cell_image(m, events, k, key, col, a, at));
        }
        assert forall|a: int| #[trigger] w.contains(a) implies !events[i].reads.contains(a)
            && !events[i].writes.dom().contains(a) by {
            assert(f.contains(a));
        }
        assert forall|a: int| #[trigger] r.contains(a) implies !events[i].writes.dom().contains(
            a,
        ) by {
            assert(f.contains(a));
        }
    }
}

pub proof fn lemma_load(
    l: &CoreLaunch,
    p: Placement,
    m: Map<Key, Line>,
    events: Map<Issue, Access>,
    k: usize,
    at: spec_fn(Cell) -> real,
    keys: Seq<Key>,
    n: Map<Key, Line>,
    data: Seq<[Float; 8]>,
)
    requires
        represents(l, p, m, events, k, at),
        located(l, p, keys),
        transfer(m, n, keys, data, k, true),
    ensures
        forall|i: int, col: int|
            0 <= i < 32 && 0 <= col < 8 ==> exchange::shared_cell(
                bits(events, k as nat),
                ideals(events, k as nat),
                base(l, p, keys[i]) + 2 * col,
                #[trigger] data[i][col],
                at,
            ),
{
    assert forall|i: int, col: int| 0 <= i < 32 && 0 <= col < 8 implies exchange::shared_cell(
        bits(events, k as nat),
        ideals(events, k as nat),
        base(l, p, keys[i]) + 2 * col,
        #[trigger] data[i][col],
        at,
    ) by {
        let key = keys[i];
        let a = base(l, p, key) + 2 * col;
        assert(cell_image(m, events, k, key, col, a, at));
        lemma_unchanged(events, k as nat, a);
    }
}

/// The event carries exact physical and ideal halves at the actual provider
/// addresses. There is no corresponding value premise for a load.
pub open spec fn matches_rows(
    l: &CoreLaunch,
    p: Placement,
    keys: Seq<Key>,
    data: Seq<[Float; 8]>,
    read: bool,
    e: Access,
    at: spec_fn(Cell) -> real,
) -> bool {
    let area = footprint(addrs(l, p, keys));
    &&& e.reads == if read {
        area
    } else {
        Set::empty()
    }
    &&& e.writes.dom() == if read {
        Set::empty()
    } else {
        area
    }
    &&& !read ==> forall|i: int, col: int|
        0 <= i < 32 && 0 <= col < 8 ==> {
            let a = base(l, p, keys[i]) + 2 * col;
            &&& packed::bf16_models(#[trigger] data[i][col], at, e.writes[a].0, e.writes[a].1)
        }
}

/// Inserting a reader, or a write elsewhere, preserves the *actual source*
/// of this cell, not just its rounded bits.
proof fn lemma_frame(events: Map<Issue, Access>, i: Issue, e: Access, k: nat, a: int)
    requires
        separated(events),
        !events.dom().contains(i),
        separated(events.insert(i, e)),
        !e.writes.dom().contains(a),
    ensures
        source(events, k, a) == source(events.insert(i, e), k, a),
        bits(events, k).get(a) == bits(events.insert(i, e), k).get(a),
        ideals(events, k).get(a) == ideals(events.insert(i, e), k).get(a),
{
    let next = events.insert(i, e);
    lemma_source(events, k, a);
    lemma_source(next, k, a);
    if let Some(j) = source(events, k, a) {
        assert(next[j].writes.dom().contains(a));
    }
    if let Some(h) = source(next, k, a) {
        assert(i != h);
        assert(events[h].writes.dom().contains(a));
    }
}

proof fn lemma_written(events: Map<Issue, Access>, i: Issue, e: Access, a: int)
    requires
        !events.dom().contains(i),
        separated(events.insert(i, e)),
        e.writes.dom().contains(a),
        0 <= a < 4294967296,
    ensures
        ({
            let next = events.insert(i, e);
            let k = e.generation + 1;
            &&& source(next, k, a) == Some(i)
            &&& bits(next, k).get(a) == Some(e.writes[a].0)
            &&& ideals(next, k).get(a) == Some(e.writes[a].1)
        }),
{
    let next = events.insert(i, e);
    lemma_source(next, e.generation + 1, a);
    assert(next[i].writes.dom().contains(a));
}

proof fn lemma_cell(
    l: &CoreLaunch,
    p: Placement,
    m: Map<Key, Line>,
    events: Map<Issue, Access>,
    k: usize,
    at: spec_fn(Cell) -> real,
    keys: Seq<Key>,
    n: Map<Key, Line>,
    data: Seq<[Float; 8]>,
    read: bool,
    i: Issue,
    e: Access,
    key: Key,
    col: int,
)
    requires
        represents(l, p, m, events, k, at),
        located(l, p, keys),
        transfer(m, n, keys, data, k, read),
        !events.dom().contains(i),
        e.generation == k,
        matches_rows(l, p, keys, data, read, e, at),
        separated(events.insert(i, e)),
        valid(l, p, key),
        0 <= col < 8,
    ensures
        cell_image(n, events.insert(i, e), k, key, col, base(l, p, key) + 2 * col, at),
{
    hide(source);
    let next = events.insert(i, e);
    let a = base(l, p, key) + 2 * col;
    assert(cell_image(m, events, k, key, col, a, at));
    lemma_half(l, p, keys, key, col);
    lemma_base(l, p, key);
    if keys.contains(key) {
        let j = choose|j: int| 0 <= j < keys.len() && #[trigger] keys[j] == key;
        assert(n.get(key) == Some(Line { generation: k, read, data: data[j] }));
        assert(available(m, key, k, read));
        if read {
            assert(n[key].data == m[key].data);
            lemma_frame(events, i, e, k as nat + 1, a);
        } else {
            lemma_written(events, i, e, a);
            assert(packed::bf16_models(data[j][col], at, e.writes[a].0, e.writes[a].1));
        }
    } else {
        assert(keys.take(32) == keys);
        assert(n.get(key) == m.get(key));
        lemma_frame(events, i, e, k as nat + 1, a);
    }
    assert forall|h: Issue| next.dom().contains(h) && (#[trigger] next[h]).generation == k implies {
        let access = next[h];
        let live = n.dom().contains(key) && n[key].generation == k;
        &&& access.reads.contains(a) ==> live && n[key].read
        &&& access.writes.dom().contains(a) ==> live && !n[key].read
    } by {
        if h != i {
            assert(next[h] == events[h]);
        }
    }
}

pub proof fn lemma_issue(
    l: &CoreLaunch,
    p: Placement,
    m: Map<Key, Line>,
    events: Map<Issue, Access>,
    k: usize,
    at: spec_fn(Cell) -> real,
    keys: Seq<Key>,
    n: Map<Key, Line>,
    data: Seq<[Float; 8]>,
    read: bool,
    i: Issue,
    e: Access,
)
    requires
        represents(l, p, m, events, k, at),
        located(l, p, keys),
        transfer(m, n, keys, data, k, read),
        !events.dom().contains(i),
        e.generation == k,
        matches_rows(l, p, keys, data, read, e, at),
    ensures
        represents(l, p, n, events.insert(i, e), k, at),
        clear(events, k as nat, e.reads, e.writes.dom()),
{
    hide(cell_image);
    let next = events.insert(i, e);
    lemma_clear(l, p, m, events, k, at, keys, read);
    lemma_add(events, i, e);
    assert forall|j: Issue| next.dom().contains(j) implies {
        let access = #[trigger] next[j];
        &&& access.generation <= k
        &&& forall|a: int| #[trigger]
            access.writes.dom().contains(a) ==> 0 <= a && a % 2 == 0 && a + 2 <= 4294967296
    } by {
        if j == i {
            assert forall|a: int| #[trigger] e.writes.dom().contains(a) implies 0 <= a && a % 2 == 0
                && a + 2 <= 4294967296 by {
                lemma_row(l, p, keys, a);
            }
        } else {
            assert(next[j] == events[j]);
        }
    }
    assert forall|key: Key, col: int|
        valid(l, p, key) && 0 <= col < 8 implies #[trigger] cell_image(
        n,
        next,
        k,
        key,
        col,
        base(l, p, key) + 2 * col,
        at,
    ) by {
        lemma_cell(l, p, m, events, k, at, keys, n, data, read, i, e, key, col);
    }
}

} // verus!
