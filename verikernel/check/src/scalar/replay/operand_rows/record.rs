//! Two gathers observe one released image. Record their union once, at the
//! physical leader issue supplied by the caller, not once per row or warp.
use super::*;
use crate::model_proofs::satisfaction_grouped::publication::*;
use fragments::{
    exchange,
    shared::{events, gather, Line},
};
use verikernel_model::launch::placement::matrix;
use verikernel_model::satisfaction::grouped::publication::*;
use verimath_model::analysis::Cut;

verus! {

proof fn lemma_selected(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    r: &Rows,
    h: int,
) -> (slot: (Key, int))
    requires
        r.exact(l, p, x, op),
        footprint(l, p, x, op).contains(h),
    ensures
        valid(l, p, slot.0),
        r.a@.contains(slot.0) || r.b@.contains(slot.0),
        0 <= slot.1 < 8,
        h == base(l, p, slot.0) + 2 * slot.1,
{
    hide(footprint);
    r.lemma_coverage(l, p, x, op, h);
    let (i, j) = choose|i: int, j: int| r.selects(l, p, i, j, h);
    if 0 <= i < r.a@.len() && h == base(l, p, r.a@[i]) + 2 * j {
        (r.a@[i], j)
    } else {
        (r.b@[i], j)
    }
}

/// Placement resolves the entire row, not just the descriptor's low bits.
/// This equivalence applies to attempted reads even before gathering data.
pub(in crate::scalar::replay) proof fn lemma_row(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    r: &Rows,
    key: Key,
    col: int,
)
    requires
        r.exact(l, p, x, op),
        valid(l, p, key),
        0 <= col < 8,
    ensures
        footprint(l, p, x, op).contains(base(l, p, key) + 2 * col) <==> r.a@.contains(key)
            || r.b@.contains(key),
{
    hide(footprint);
    let h = base(l, p, key) + 2 * col;
    if footprint(l, p, x, op).contains(h) {
        let (other, j) = lemma_selected(l, p, x, op, r, h);
        crate::model_proofs::launch_placement::matrix::lemma_unique(
            l,
            p,
            key.0,
            other.0,
            binding(l, p, key.0)->Some_0,
            binding(l, p, other.0)->Some_0,
            h,
        );
        assert(key == other);
    } else if r.a@.contains(key) || r.b@.contains(key) {
        let keys = if r.a@.contains(key) {
            r.a@
        } else {
            r.b@
        };
        let i = choose|i: int| 0 <= i < keys.len() && #[trigger] keys[i] == key;
        assert(r.selects(l, p, i, col, h));
        r.lemma_coverage(l, p, x, op, h);
    }
}

/// Including the new reader in the staged image cannot change its writer.
proof fn lemma_reader(ev: Map<Issue, Access>, i: Issue, e: Access, k: nat, h: int)
    requires
        separated(ev),
        !ev.dom().contains(i),
        e.writes == Map::<int, (u16, Cut)>::empty(),
        separated(ev.insert(i, e)),
    ensures
        bits(ev, k).get(h) == bits(ev.insert(i, e), k).get(h),
        ideals(ev, k).get(h) == ideals(ev.insert(i, e), k).get(h),
{
    let next = ev.insert(i, e);
    lemma_source(ev, k, h);
    lemma_source(next, k, h);
    if let Some(j) = source(ev, k, h) {
        assert(next[j].writes.dom().contains(h));
    }
    if let Some(j) = source(next, k, h) {
        assert(j != i);
        assert(ev[j].writes.dom().contains(h));
    }
    assert(source(ev, k, h) == source(next, k, h));
}

proof fn lemma_insert(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    r: &Rows,
    n: Map<Key, Line>,
    ev: Map<Issue, Access>,
    k: usize,
    at: spec_fn(Cell) -> real,
    i: Issue,
    e: Access,
)
    requires
        r.exact(l, p, x, op),
        events::represents(l, p, n, ev, k, at),
        forall|key: Key|
            r.a@.contains(key) || r.b@.contains(key) ==> #[trigger] n.dom().contains(key)
                && n[key].generation == k && n[key].read,
        !ev.dom().contains(i),
        e.generation == k,
        e.reads == footprint(l, p, x, op),
        e.writes == Map::<int, (u16, Cut)>::empty(),
    ensures
        events::represents(l, p, n, ev.insert(i, e), k, at),
        clear(ev, k as nat, e.reads, e.writes.dom()),
{
    hide(footprint);
    hide(source);
    // Tracking already holds after each gather, before inserting the reader.
    assert forall|j: Issue|
        ev.dom().contains(j) && (#[trigger] ev[j]).generation == k implies compatible(
        e.reads,
        e.writes.dom(),
        ev[j],
    ) by {
        assert forall|h: int| #[trigger] e.reads.contains(h) implies !ev[j].writes.dom().contains(
            h,
        ) by {
            let (key, col) = lemma_selected(l, p, x, op, r, h);
            assert(n.dom().contains(key));
            assert(events::cell_image(n, ev, k, key, col, h, at));
        }
    }
    lemma_add(ev, i, e);
    let next = ev.insert(i, e);
    assert forall|j: Issue| next.dom().contains(j) implies {
        let access = #[trigger] next[j];
        &&& access.generation <= k
        &&& forall|h: int| #[trigger]
            access.writes.dom().contains(h) ==> 0 <= h && h % 2 == 0 && h + 2 <= 4294967296
    } by {
        if j != i {
            assert(next[j] == ev[j]);
        }
    }
    assert forall|key: Key, col: int|
        valid(l, p, key) && 0 <= col < 8 implies #[trigger] events::cell_image(
        n,
        next,
        k,
        key,
        col,
        base(l, p, key) + 2 * col,
        at,
    ) by {
        let h = base(l, p, key) + 2 * col;
        assert(events::cell_image(n, ev, k, key, col, h, at));
        lemma_reader(ev, i, e, k as nat + 1, h);
        lemma_row(l, p, x, op, r, key, col);
        assert forall|j: Issue|
            next.dom().contains(j) && (#[trigger] next[j]).generation == k implies {
            let live = n.dom().contains(key) && n[key].generation == k;
            &&& next[j].reads.contains(h) ==> live && n[key].read
            &&& next[j].writes.dom().contains(h) ==> live && !n[key].read
        } by {
            if j != i {
                assert(next[j] == ev[j]);
            }
        }
    }
}

/// SS gathers both tiles and RS only B. Each logical occurrence retains its
/// own index, including repeated rows within a tile and aliases across tiles.
pub(in crate::scalar::replay) proof fn lemma_record(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    r: &Rows,
    m: Map<Key, Line>,
    mid: Map<Key, Line>,
    n: Map<Key, Line>,
    ev: Map<Issue, Access>,
    k: usize,
    at: spec_fn(Cell) -> real,
    a: Seq<[Float; 8]>,
    b: Seq<[Float; 8]>,
    i: Issue,
) -> (e: Access)
    requires
        r.exact(l, p, x, op),
        events::represents(l, p, m, ev, k, at),
        gather::sampled(m, mid, r.a@, a, k),
        gather::sampled(mid, n, r.b@, b, k),
        !ev.dom().contains(i),
    ensures
        e == (Access { generation: k as nat, reads: footprint(l, p, x, op), writes: Map::empty() }),
        events::represents(l, p, n, ev.insert(i, e), k, at),
        clear(ev, k as nat, e.reads, e.writes.dom()),
        forall|key: Key|
            valid(l, p, key) ==> (e.reads.contains(#[trigger] base(l, p, key)) <==> r.a@.contains(
                key,
            ) || r.b@.contains(key)),
        forall|j: int, col: int|
            0 <= j < r.a@.len() && 0 <= col < 8 ==> exchange::shared_cell(
                bits(ev, k as nat),
                ideals(ev, k as nat),
                base(l, p, r.a@[j]) + 2 * col,
                #[trigger] a[j][col],
                at,
            ),
        forall|j: int, col: int|
            0 <= j < r.b@.len() && 0 <= col < 8 ==> exchange::shared_cell(
                bits(ev, k as nat),
                ideals(ev, k as nat),
                base(l, p, r.b@[j]) + 2 * col,
                #[trigger] b[j][col],
                at,
            ),
        forall|row: int, u: int|
            op is WgmmaMmaAsyncSsBf16 && 0 <= row < 64 && 0 <= u < 16 ==> exchange::shared_cell(
                bits(ev, k as nat),
                ideals(ev, k as nat),
                #[trigger] a_key(l, p, x, op, row, u),
                a[2 * row + u / 8][u % 8],
                at,
            ),
        forall|col: int, u: int|
            0 <= col < width(op) && 0 <= u < 16 ==> exchange::shared_cell(
                bits(ev, k as nat),
                ideals(ev, k as nat),
                #[trigger] b_key(l, p, x, op, col, u),
                b[2 * col + u / 8][u % 8],
                at,
            ),
{
    hide(footprint);
    hide(events::represents);
    hide(exchange::shared_cell);
    let e = Access { generation: k as nat, reads: footprint(l, p, x, op), writes: Map::empty() };
    gather::lemma_sampled(l, p, m, ev, k, at, r.a@, mid, a);
    gather::lemma_sampled(l, p, mid, ev, k, at, r.b@, n, b);
    assert forall|key: Key|
        r.a@.contains(key) || r.b@.contains(key) implies #[trigger] n.dom().contains(key)
        && n[key].generation == k && n[key].read by {
        if r.b@.contains(key) {
            let j = choose|j: int| 0 <= j < r.b@.len() && #[trigger] r.b@[j] == key;
            assert(n.get(key) == Some(Line { generation: k, read: true, data: b[j] }));
        } else {
            let j = choose|j: int| 0 <= j < r.a@.len() && #[trigger] r.a@[j] == key;
            assert(mid.get(key) == Some(Line { generation: k, read: true, data: a[j] }));
            assert(n.get(key) == mid.get(key));
        }
    }
    lemma_insert(l, p, x, op, r, n, ev, k, at, i, e);
    assert forall|key: Key| valid(l, p, key) implies (e.reads.contains(#[trigger] base(l, p, key))
        <==> r.a@.contains(key) || r.b@.contains(key)) by {
        lemma_row(l, p, x, op, r, key, 0);
    }
    e
}

} // verus!
